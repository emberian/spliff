//! ECDSA authorization workloads. The public compiler and the prover emit the
//! same fixed wiring. RustCrypto computes hints and rejects bad inputs early.
//! All signature equations, including the recovery choice, are also constrained.
//!
//! Integers at the API boundary are big endian. Points are uncompressed X || Y
//! without the SEC1 prefix. Signatures are raw r || s, with low s required.
//! Use a trusted public compiler and an enrolled commitment for verification.
//! These experimental proofs do not upgrade the security of the signing key.
use crate::solana_slot::crypto::{at, canonical, Circuit, Field, F};
use crate::{linear, public_table, table, Result, Witness};
use k256::elliptic_curve::sec1::ToEncodedPoint;
use num_bigint::BigUint as Nat;
use sha2::{Digest, Sha256};
use spliff_core::{
    srel::{
        ssa::{SsaBit, SsaDag},
        HotwireLinkSpec, Port, SparseRow,
    },
    SrelBundle, TableSpec,
};

mod curve;
mod passkey;
pub use passkey::{commitment, Passkey, RelyingParty, Wallet};

#[cfg(test)]
mod tests;

/// Ethereum transaction signature with the ecrecover precompile's v encoding.
/// The public claim includes the exact signature as well as the recovered key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ethereum {
    pub msg_hash: [u8; 32],
    pub public_key: [u8; 64],
    pub signature: [u8; 64],
    pub v: u8,
}

impl Ethereum {
    pub fn recover(msg_hash: [u8; 32], signature: [u8; 64], v: u8) -> Result<Self> {
        use k256::ecdsa::{RecoveryId, Signature, VerifyingKey};
        if !matches!(v, 27 | 28) {
            return Err("expected ecrecover v of 27 or 28".into());
        }
        let sig = Signature::from_slice(&signature).map_err(|_| "invalid secp256k1 scalars")?;
        if sig.normalize_s().is_some() {
            return Err("high-s Ethereum signature".into());
        }
        let id = RecoveryId::new(v == 28, false);
        let key = VerifyingKey::recover_from_prehash(&msg_hash, &sig, id)
            .map_err(|_| "invalid Ethereum recovery")?;
        Ok(Self {
            msg_hash,
            signature,
            v,
            public_key: key.to_encoded_point(false).as_bytes()[1..].try_into()?,
        })
    }

    fn nonce(&self) -> Result<[u8; 64]> {
        if self != &Self::recover(self.msg_hash, self.signature, self.v)? {
            return Err("wrong recovered Ethereum key".into());
        }
        let mut compressed = [0u8; 33];
        compressed[0] = 2 + (self.v - 27);
        compressed[1..].copy_from_slice(&self.signature[..32]);
        let r =
            k256::PublicKey::from_sec1_bytes(&compressed).map_err(|_| "invalid recovery point")?;
        Ok(r.to_encoded_point(false).as_bytes()[1..].try_into()?)
    }
}

fn witness(name: &str, n: usize) -> Result<Witness> {
    if n == 0 {
        return Err("ECDSA needs at least one signature".into());
    }
    let mut w = Witness::new(name, &[]);
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![],
    });
    Ok(w)
}

// The scalar boundary is a reusable matrix. Signature limbs are little endian
// in this table. On P-256 both scalars are private.
fn scalar_table(n: &Nat, public: bool) -> TableSpec {
    let mut t = if public {
        public_table("ecdsa_scalars", 512, 0)
    } else {
        table("ecdsa_scalars", 512)
    };
    canonical(&mut t, 2, 256, n);
    canonical(&mut t, 258, 256, &((n >> 1usize) + 1u8));
    for base in [2, 258] {
        // The OR of a group equals the OR of its population count bits.
        let mut wires: Vec<_> = (base..base + 256).collect();
        while wires.len() > 5 {
            wires = wires
                .chunks(31)
                .flat_map(|group| crate::Builder::new(&mut t).popcount(group))
                .collect();
        }
        let mut dag = SsaDag::new();
        let nonzero = wires.into_iter().fold(SsaBit::ZERO, |acc, w| {
            let bit = dag.external(w);
            dag.or(acc, bit)
        });
        let wire = dag.lower_into(&mut t, &[nonzero])[0];
        linear(&mut t, [(wire, 1), (1, -1)]);
    }
    t
}

fn scalars<'a>(f: &'a Field<'a>, sig: &[u8; 64], public: bool) -> [F<'a>; 2] {
    let mut le = *sig;
    le[..32].reverse();
    le[32..].reverse();
    let row = f.c.row("ecdsa_scalars", || scalar_table(&f.p, public), &le);
    std::array::from_fn(|i| {
        f.from_port(
            at(row, i * 256),
            Nat::from_bytes_le(&le[32 * i..32 * i + 32]),
        )
    })
}

fn ethereum(rows: &[Ethereum], proving: bool) -> Result<Witness> {
    let mut w = witness("ecdsa/secp256k1", rows.len())?;
    let c = if proving {
        Circuit::new(&w)
    } else {
        Circuit::relation(&w)
    };
    let curve = curve::Curve::new(&c, false);
    for tx in rows {
        let nonce = if proving { tx.nonce()? } else { [0; 64] };
        let mut data = [0u8; 97];
        data[..32].copy_from_slice(&tx.msg_hash);
        data[32..96].copy_from_slice(&tx.public_key);
        data[96] = tx.v;
        let row = c.row(
            "ethereum",
            || {
                let mut t = public_table("", 776, 0);
                // 27 and 28 differ in bits 0..2. Bit 2 is the parity of R.y.
                let v = 2 + 768;
                for i in 0..2 {
                    linear(&mut t, [(v + i, 1), (v + 2, 1), (1, -1)]);
                }
                for i in 3..8 {
                    linear(&mut t, [(v + i, 1), ((27 >> i) & 1, -1)]);
                }
                t
            },
            &data,
        );
        let sig = scalars(&curve.scalar, &tx.signature, true);
        let q = curve.point(&tx.public_key);
        let r = curve.point(&nonce);
        let (digest, z) = curve.reduce(&Nat::from_bytes_be(&tx.msg_hash));
        for i in 0..32 {
            c.copy(at(row, 8 * (31 - i)), at(digest, 8 * i), 8);
            c.copy(at(row, 256 + 8 * (31 - i)), at(q.x.port, 8 * i), 8);
            c.copy(at(row, 512 + 8 * (31 - i)), at(q.y.port, 8 * i), 8);
        }
        c.copy(r.x.port, sig[0].port, 256);
        c.copy(r.y.port, at(row, 770), 1);
        curve.verify(q, r, sig, z);
    }
    c.finish(&mut w)?;
    Ok(w)
}

/// Construct the relation and public statement without any nonce-point hints.
pub fn ethereum_statement(rows: &[Ethereum]) -> Result<(SrelBundle, Vec<u8>)> {
    let w = ethereum(rows, false)?;
    Ok((w.srel, w.statement))
}

pub fn secp256k1(rows: &[Ethereum]) -> Result<Witness> {
    ethereum(rows, true)
}

/// Deterministic test identities for CLI demonstrations only.
pub fn batch(name: &str, count: usize) -> Result<Witness> {
    if count == 0 {
        return Err("expected a positive --count".into());
    }
    match name {
        "p256-passkey" => passkey::demo(count),
        "secp256k1" => {
            let mut rows = Vec::new();
            rows.try_reserve_exact(count)?;
            for i in 0..count {
                rows.push(ethereum_demo(i)?);
            }
            secp256k1(&rows)
        }
        _ => Err("expected p256-passkey or secp256k1".into()),
    }
}

fn ethereum_demo(i: usize) -> Result<Ethereum> {
    let seed = Sha256::new()
        .chain_update(b"spliff/eth/demo")
        .chain_update((i as u64).to_be_bytes())
        .finalize();
    let key = k256::ecdsa::SigningKey::from_bytes(&seed).map_err(|_| "invalid demo key")?;
    let z: [u8; 32] = sha3::Keccak256::new()
        .chain_update(b"spliff/tx")
        .chain_update((i as u64).to_be_bytes())
        .finalize()
        .into();
    let (sig, id) = key
        .sign_prehash_recoverable(&z)
        .map_err(|_| "Ethereum signing failed")?;
    Ethereum::recover(z, sig.to_bytes().into(), 27 + id.to_byte())
}
