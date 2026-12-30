//! End-to-end timings, including the prover's transcript and terminal work.
use spliff_apps::hashes::{batch, Hash};
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile};
use spliff_prover::try_prove_relation_with_profile;
use spliff_verify::VerifierKey;
use spliff_vulkan::VulkanRdnaEngine;
use std::time::Instant;

fn main() -> spliff_apps::Result<()> {
    let device = VulkanRdnaEngine::try_new()?;
    println!("device={}", device.device_name());
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        let rows: usize = args.next().ok_or("expected hash and row count")?.parse()?;
        let w = batch(Hash::parse(&name)?, rows, false)?;
        let streams = w.streams();
        let now = Instant::now();
        let proof = try_prove_relation_with_profile(
            &device,
            &w.srel,
            &w.statement,
            &streams,
            PrivacyMode::ZkConstantTime,
            TerminalProfile::ZeroAbortZk,
        )
        .map_err(|e| format!("prover failed {e:?}"))?;
        let elapsed = now.elapsed();
        let parsed = SpliffProof::from_bytes(&proof).ok_or("malformed receipt")?;
        assert!(!parsed.needs_replay());
        let vk = VerifierKey::from_srel(w.srel);
        assert!(vk.verify(&w.statement, &proof));
        println!(
            "{name} rows={rows} columns={} prove_ms={:.3} verified",
            parsed.columns,
            elapsed.as_secs_f64() * 1e3
        );
        let mut changed = proof.clone();
        for i in 0..25 {
            let offset = (2 * i + 1) * proof.len() / 50;
            changed[offset] ^= 1 << (i % 8);
            assert!(!vk.verify(&w.statement, &changed), "tamper at {offset}");
            changed[offset] = proof[offset];
        }
        println!("{name} rows={rows} 25/25 tampers rejected");
    }
    Ok(())
}
