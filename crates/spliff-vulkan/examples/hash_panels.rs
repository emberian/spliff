//! Time the actual application schedules. Reject unsupported shapes explicitly.
use spliff_apps::hashes::{batch, Hash};
use spliff_core::PrivacyMode;
use spliff_prover::FusedTableEngine;
use spliff_vulkan::VulkanRdnaEngine;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let n = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "65536".into())
        .parse()?;
    let device = VulkanRdnaEngine::try_new()?;
    println!("device={} rows={n}", device.device_name());
    for hash in [Hash::Sha256, Hash::Blake3, Hash::Simon128, Hash::Keccak] {
        let w = batch(hash, n, false)?;
        let t = &w.srel.tables[0];
        let input = w.streams()[0];
        let privacy = PrivacyMode::ZkConstantTime;
        let seed = w.srel.vk_digest();
        println!(
            "{hash:?} table={} wires={} ops={} nonlinear={}",
            t.name,
            t.num_wires,
            t.forward_schedule.len(),
            t.constraints
                .iter()
                .filter(|r| r.mul_pair.is_some())
                .count()
        );
        let state = match device.try_prove_table(0, t, input, &seed, privacy) {
            Ok(s) => s,
            Err(e) => {
                println!("unsupported {e}");
                continue;
            }
        };
        let stats = state.telemetry;
        stats.assert_no_reread_regression();
        println!(
            "{hash:?} panels={} stage1_ms={:.3} trace_ms={:.3} folded_bytes={}",
            state.num_panels,
            stats.stage1_fused_ms,
            stats.trace_ms,
            4 * state.folded_z.len() + 2048 * state.folded_b4_cm.len()
        );
        if n <= 1024 || std::env::var_os("SPLIFF_COMPARE_CPU").is_some() {
            let cpu = spliff_cpu::CpuEngine::new().prove_table_fused(0, t, input, &seed, privacy);
            assert_eq!(state.panel_commitments_digest, cpu.panel_commitments_digest);
            assert!(state.folded_z == cpu.folded_z && state.folded_b4_cm == cpu.folded_b4_cm);
            println!("{hash:?} CPU parity OK");
        }
    }
    Ok(())
}
