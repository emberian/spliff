//! Full hash job. The verifier is initialized only from the encoded relation.
use spliff_apps::hashes::{batch, Hash};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle};
use spliff_cpu::CpuEngine;
use spliff_prover::try_prove_relation;
use spliff_verify::VerifierKey;

#[test]
#[ignore = "full 65,536-row standalone acceptance target"]
fn sha256_64k_standalone() {
    let w = batch(Hash::Sha256, 65536, false).unwrap();
    let bytes = w.srel.encode();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&bytes).unwrap());
    let now = std::time::Instant::now();
    let mut proof = try_prove_relation(
        &CpuEngine::new(),
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    let elapsed = now.elapsed();
    let p = SpliffProof::from_bytes(&proof).unwrap();
    vk.warm_folded();
    let v_start = std::time::Instant::now();
    let ok = vk.verify(&w.statement, &proof);
    let v_elapsed = v_start.elapsed();
    eprintln!(
        "SHA64K {} wires, {} panels, {} bytes, cols={}, prove {elapsed:?}, verify {v_elapsed:?}, needs replay {}",
        w.srel.tables[0].num_wires,
        p.tables[0].num_panels,
        proof.len(),
        p.columns,
        p.needs_replay()
    );
    assert!(!p.needs_replay());
    assert!(proof.len() < 300_000);
    assert!(ok);
    for i in 0..25 {
        let at = (proof.len() - 1) * i / 24;
        proof[at] ^= 1 << (i % 8);
        assert!(!vk.verify(&w.statement, &proof));
        proof[at] ^= 1 << (i % 8);
    }
}
