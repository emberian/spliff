//! Only the serialized public inputs cross the prover/verifier boundary.
use spliff_apps::{
    zkml_and_contracts::{contract, qwen_workload},
    Result,
};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile};
use spliff_prover::try_prove_relation_with_profile;
use spliff_verify::VerifierKey;

#[test]
fn standalone_compact_packets() -> Result<()> {
    let notes = contract("shielded-transfer", 1)?;
    // The public row identifies the note format. Four 64-bit demo
    // images fit a direct opening. Four BLAKE3 digests require PCS.
    let note_packet = match notes.srel.tables[0].public_ties {
        256 => (notes, 1, 20),
        1024 => (notes, 3, 128),
        width => panic!("unexpected note statement width {width}"),
    };
    for (w, columns, kib) in [
        (qwen_workload(None, 64, None)?, 1, 22),
        (contract("spl", 1)?, 1, 20),
        note_packet,
    ] {
        let bytes = w.srel.encode();
        let mut proof = try_prove_relation_with_profile(
            &spliff_cpu::CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            TerminalProfile::CompactZk,
        )
        .unwrap();
        let mut stmt = w.statement.clone();
        drop(w);
        let parsed = SpliffProof::from_bytes(&proof).unwrap();
        assert!(!parsed.needs_replay());
        assert_eq!(parsed.profile, TerminalProfile::CompactZk);
        assert_eq!(parsed.columns, columns);
        assert!(proof.len() < kib * 1024, "{} bytes", proof.len());

        let vk = VerifierKey::from_srel(SrelBundle::decode(&bytes).unwrap());
        assert!(vk.verify(&stmt, &proof));
        let (s, digest) = SrelBundle::decode_single_table_for_verify(&bytes).unwrap();
        let single = VerifierKey::from_srel_with_digest(s, digest);
        assert!(single.verify_single_table(&stmt, &proof));
        if std::env::var_os("SPLIFF_MEASURE_VERIFY").is_some() {
            let mut times = [std::time::Duration::ZERO; 101];
            for t in &mut times {
                let start = std::time::Instant::now();
                assert!(vk.verify(&stmt, &proof));
                *t = start.elapsed();
            }
            times.sort_unstable();
            eprintln!(
                "{} {} bytes, warm verify median {:?}, p95 {:?}",
                vk.srel.name,
                proof.len(),
                times[50],
                times[95]
            );
        }
        for i in [0, stmt.len() / 2, stmt.len() - 1] {
            stmt[i] ^= 1;
            assert!(!vk.verify(&stmt, &proof));
            stmt[i] ^= 1;
        }
        for i in [0, proof.len() / 2, proof.len() - 1] {
            proof[i] ^= 1;
            assert!(!vk.verify(&stmt, &proof));
            proof[i] ^= 1;
        }
    }
    Ok(())
}
