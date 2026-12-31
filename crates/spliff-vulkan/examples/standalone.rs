//! End-to-end timings, including the prover's transcript and terminal work.
use spliff_apps::hashes::{batch, Hash};
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile};
use spliff_prover::{
    folded::prove_folded_standalone_with_engine, prove_b4_standalone_with_engine, try_prove_hiding,
};
use spliff_verify::VerifierKey;
use spliff_vulkan::VulkanRdnaEngine;
use std::time::Instant;

fn main() -> spliff_apps::Result<()> {
    let device = VulkanRdnaEngine::try_new()?;
    println!("device={}", device.device_name());
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        let rows: usize = args.next().ok_or("expected hash and row count")?.parse()?;
        let (route, name) = name.split_once('/').unwrap_or(("auto", &name));
        let w = batch(Hash::parse(name)?, rows, false)?;
        let streams = w.streams();
        let mode = PrivacyMode::default();
        let profile = TerminalProfile::ZeroAbortZk;
        let vk = VerifierKey::from_srel(w.srel.clone());
        let now = Instant::now();
        let proof = match route {
            "pm60" => prove_folded_standalone_with_engine(
                Some(&device),
                &vk,
                &w.statement,
                &streams,
                mode,
                profile,
            ),
            "b4" => {
                prove_b4_standalone_with_engine(&device, &vk, &w.statement, &streams, mode, profile)
            }
            "auto" => try_prove_hiding(&device, &w.srel, &w.statement, &streams, mode, profile),
            _ => return Err("use b4/hash, pm60/hash or hash".into()),
        }
        .map_err(|e| format!("prover failed {e:?}"))?;
        let elapsed = now.elapsed();
        let parsed = SpliffProof::from_bytes(&proof).ok_or("malformed receipt")?;
        assert!(!parsed.needs_replay());
        match route {
            "pm60" => assert_eq!(parsed.columns, 3),
            "b4" => assert_eq!(parsed.columns, 5),
            _ => {}
        }
        assert!(vk.verify_hiding(&w.statement, &proof, profile));
        println!(
            "{name} rows={rows} columns={} prove_ms={:.3} verify_hiding OK",
            parsed.columns,
            elapsed.as_secs_f64() * 1e3
        );
        let mut changed = proof.clone();
        for i in 0..25 {
            let offset = (2 * i + 1) * proof.len() / 50;
            changed[offset] ^= 1 << (i % 8);
            assert!(
                !vk.verify_hiding(&w.statement, &changed, profile),
                "tamper at {offset}"
            );
            changed[offset] = proof[offset];
        }
        println!("{name} rows={rows} 25/25 tampers rejected");
    }
    Ok(())
}
