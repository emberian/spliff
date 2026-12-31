use super::*;
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile};
use spliff_cpu::CpuEngine;
use spliff_verify::VerifierKey;
use std::time::Instant;

fn receipt(w: &Witness, public: (SrelBundle, Vec<u8>), columns: u8) -> (VerifierKey, Vec<u8>) {
    let (s, stmt) = public;
    let mut wires = 0;
    for (table, stream) in s.tables.iter().zip(w.streams()) {
        let rows = stream.total_rows();
        wires += u64::from(table.num_wires) * rows;
        eprintln!("{} {} x {}", table.name, table.num_wires, rows);
    }
    if let Some(hw) = &s.hotwire {
        use spliff_core::srel::WireLink;
        let mut expanded = 0;
        let mut copied = 0;
        for link in &hw.bindings {
            let count = u64::from(link.repetitions());
            expanded += count;
            if let WireLink::Copy(_, _, bits) = link.instance(0).unwrap() {
                copied += count * u64::from(bits);
            }
        }
        eprintln!(
            "{} {wires} wires, {} links, {expanded} expanded, {copied} copied bits",
            s.name,
            hw.bindings.len()
        );
    }
    assert_eq!(w.srel.vk_digest(), s.vk_digest());
    assert_eq!(w.statement, stmt);
    let encoded = s.encode();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&encoded).unwrap());
    let start = Instant::now();
    let proof = spliff_prover::try_prove_relation_with_profile(
        &CpuEngine::new(),
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::default(),
        TerminalProfile::CompactZk,
    )
    .unwrap();
    let elapsed = start.elapsed();
    let parsed = SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(parsed.columns, columns);
    let start = Instant::now();
    assert!(vk.verify(&stmt, &proof));
    eprintln!(
        "{} columns={columns}, {} bytes, prove {elapsed:?}, verify {:?}",
        s.name,
        proof.len(),
        start.elapsed()
    );
    assert!(vk.masks_transcript(&proof));
    if columns == 1 {
        assert!(proof.len() < 25 * 1024);
    }
    if let Some(module) = std::env::var_os("SPLIFF_ECDSA_WASM") {
        wasm(module, &encoded, &stmt, &proof);
    }
    for i in [0, 32] {
        let mut bad = stmt.clone();
        bad[i] ^= 1;
        assert!(!vk.verify(&bad, &proof));
    }
    (vk, proof)
}

#[test]
fn one_passkey() -> Result<()> {
    let (wallet, opening) = passkey::demo_row(0)?;
    let w = passkey::DEMO.passkeys(&[wallet], std::slice::from_ref(&opening))?;
    assert_eq!(&w.statement[..32], &wallet.challenge);
    assert_eq!(&w.statement[32..64], &wallet.commitment);
    assert_eq!(&w.statement[64..75], crate::APP_DOMAIN);
    let encoded = w.srel.encode();
    for secret in [&opening.public_key[..], &opening.signature, &opening.salt] {
        assert!(!encoded.windows(secret.len()).any(|x| x == secret));
        assert!(!w.statement.windows(secret.len()).any(|x| x == secret));
    }
    receipt(&w, passkey::DEMO.statement(&[wallet])?, 5);
    Ok(())
}

fn high_s(signature: &[u8; 64], p256: bool) -> [u8; 32] {
    let w = Witness::new("high-s", &[]);
    let c = Circuit::new(&w);
    let curve = curve::Curve::new(&c, p256);
    let high = &curve.scalar.p - Nat::from_bytes_be(&signature[32..]);
    high.to_bytes_be().as_slice().try_into().unwrap()
}

#[test]
fn one_ethereum() -> Result<()> {
    // RustCrypto k256's ethers-rs Ethereum transaction recovery vector.
    let tx = Nat::parse_bytes(
        b"e9808504e3b29200831e848094f0109fc8df283027b6285cc889f5aa624eac1f55843b9aca0080018080",
        16,
    )
    .unwrap();
    let sig = Nat::parse_bytes(b"c9cf86333bcb065d140032ecaab5d9281bde80f21b9687b3e94161de42d51895727a108a0b8d101465414033c3f705a9c7b826e596766046ee1183dbc8aeaa68",16).unwrap();
    let z = sha3::Keccak256::digest(tx.to_bytes_be()).into();
    let row = Ethereum::recover(z, sig.to_bytes_be().as_slice().try_into()?, 27)?;
    let rows = std::slice::from_ref(&row);
    let w = secp256k1(rows)?;
    let (vk, proof) = receipt(&w, ethereum_statement(rows)?, 5);
    let other = ethereum_demo(1)?;
    for i in 0..8 {
        let mut bad = row.clone();
        match i {
            0 => bad.msg_hash[0] ^= 1,
            1 => bad.public_key = other.public_key,
            2 => bad.public_key.fill(0),
            3 => bad.signature[32..].fill(0),
            4 => bad.signature[32..].copy_from_slice(&high_s(&row.signature, false)),
            5 => bad.v = 28,
            6 => bad.signature[7] ^= 1,
            _ => bad.signature[49] ^= 1,
        }
        let rows = std::slice::from_ref(&bad);
        assert!(secp256k1(rows).is_err());
        let (s, stmt) = ethereum_statement(rows)?;
        assert_eq!(s.vk_digest(), vk.vk_digest);
        assert!(!vk.verify(&stmt, &proof));
    }
    Ok(())
}

#[test]
fn two_ethereum() -> Result<()> {
    let rows = [ethereum_demo(0)?, ethereum_demo(1)?];
    let w = secp256k1(&rows)?;
    let (vk, proof) = receipt(&w, ethereum_statement(&rows)?, 5);
    let mut changed = rows;
    changed[1].msg_hash[31] ^= 1;
    assert!(!vk.verify(&ethereum_statement(&changed)?.1, &proof));
    Ok(())
}

#[test]
fn scalar_boundary_direct() -> Result<()> {
    let mut w = Witness::new("secp256k1/scalars", &[]);
    let c = Circuit::new(&w);
    let curve = curve::Curve::new(&c, false);
    let mut sig = ethereum_demo(0)?.signature;
    sig[..32].reverse();
    sig[32..].reverse();
    w.output_table(
        scalar_table(&curve.scalar.p, true),
        1,
        Some(sig.to_vec()),
        1,
        |_, _| {},
    );
    receipt(&w, (w.srel.clone(), w.statement.clone()), 1);
    // Rebind the transcript too, so the verifier must read the public ties.
    for bad_s in [
        Nat::default(),
        &curve.scalar.p - Nat::from_bytes_le(&sig[32..]),
        curve.scalar.p.clone(),
    ] {
        let mut claimed = w.statement.clone();
        let bytes = bad_s.to_bytes_le();
        claimed[32..64].fill(0);
        claimed[32..32 + bytes.len()].copy_from_slice(&bytes);
        assert!(!crate::reprove::claim(
            &w.srel,
            &w.statement,
            &claimed,
            &w.streams()
        ));
    }
    Ok(())
}

// Optional zero-import check with the same .srel bytes and receipt. Build
// spliff-verify with --no-default-features --features wasm --target
// wasm32-unknown-unknown --lib --crate-type=cdylib and set SPLIFF_ECDSA_WASM.
fn wasm(module: std::ffi::OsString, srel: &[u8], stmt: &[u8], proof: &[u8]) {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut child = Command::new("node")
        .args([
            "-e",
            r#"
        const fs = require('node:fs'), assert = require('node:assert/strict');
        const mod = new WebAssembly.Module(fs.readFileSync(process.argv[1]));
        assert.equal(WebAssembly.Module.imports(mod).length, 0);
        const w = new WebAssembly.Instance(mod).exports;
        const bytes = fs.readFileSync(0);
        const key = Number(process.argv[2]), n = Number(process.argv[3]);
        const p = w.alloc_buf(bytes.length) >>> 0;
        assert(p);
        new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes);
        assert.equal(w.init_vk(p,key),1);
        const verify = () => w.verify_receipt(p+key,n,p+key+n,bytes.length-key-n);
        const start = performance.now();
        assert.equal(verify(),1);
        console.error('zero-import Wasm verify', performance.now()-start, 'ms');
        for (const offset of [0,32]) {
            new Uint8Array(w.memory.buffer)[p+key+offset] ^= 1;
            assert.equal(verify(),0);
            new Uint8Array(w.memory.buffer)[p+key+offset] ^= 1;
        }
    "#,
        ])
        .arg(module)
        .arg(srel.len().to_string())
        .arg(stmt.len().to_string())
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    for bytes in [srel, stmt, proof] {
        child.stdin.as_mut().unwrap().write_all(bytes).unwrap();
    }
    assert!(child.wait().unwrap().success());
}

#[test]
fn scalar_ranges() {
    for p256 in [true, false] {
        let w = Witness::new("ranges", &[]);
        let c = Circuit::new(&w);
        let curve = curve::Curve::new(&c, p256);
        let n = &curve.scalar.p;
        let half = n >> 1usize;
        let t = scalar_table(n, false);
        let accepts = |r: Nat, s: Nat| {
            let bits: Vec<_> = [r, s]
                .into_iter()
                .flat_map(|x| (0..256).map(move |i| x.bit(i)))
                .collect();
            t.checked_row(&[], &bits).is_some()
        };
        let one = Nat::from(1u8);
        assert!(accepts(n - 1u8, half.clone()));
        assert!(!accepts(Nat::default(), one.clone()));
        assert!(!accepts(n.clone(), one.clone()));
        assert!(!accepts(one.clone(), Nat::default()));
        assert!(!accepts(one.clone(), half + 1u8));
        assert!(!accepts(one, n.clone()));
    }
}

#[test]
fn wrong_passkey_inputs() -> Result<()> {
    let (wallet, opening) = passkey::demo_row(0)?;
    let (_, other) = passkey::demo_row(1)?;
    for i in 0..11 {
        let mut public = wallet;
        let mut bad = opening.clone();
        match i {
            0 => public.challenge[4] ^= 1,
            1 => public.commitment[0] ^= 1,
            2 | 3 => {
                if i == 2 {
                    bad.public_key = other.public_key;
                } else {
                    bad.public_key.fill(0);
                }
                public.commitment = commitment(&bad.public_key, &bad.salt);
            }
            4 => bad.signature[32..].fill(0),
            5 => bad.signature[32..].copy_from_slice(&high_s(&opening.signature, true)),
            6 => bad.authenticator_data[32] = 1,
            7 => bad.authenticator_data[0] ^= 1,
            8 => bad.signature[7] ^= 1,
            9 => bad.signature[49] ^= 1,
            _ => bad.authenticator_data[36] ^= 1,
        }
        assert!(passkey::DEMO.passkeys(&[public], &[bad]).is_err());
    }
    Ok(())
}
