//! Paired warm SHA comparisons with replay-bound receipts.
//! Usage: composite cpu cpu+vulkan+xdna2 [65536] [5] [--privacy constant-time]
use spliff_apps::{
    hashes::{batch, Hash},
    Result,
};
use spliff_core::PROOF_MAGIC;
use spliff_cpu::CpuEngine;
use spliff_ffi::fleet::Fleet;
use spliff_prover::{cascade, replay_seed, FusedTableEngine};
use spliff_verify::VerifierKey;
use std::time::Instant;

fn main() -> Result<()> {
    let (args, privacy) = spliff_ffi::benchmark_args(std::env::args().skip(1))?;
    let mut args = args.into_iter();
    let names = [
        args.next().ok_or("missing baseline")?,
        args.next().ok_or("missing candidate")?,
    ];
    let rows = args.next().map_or(Ok(65536), |r| r.parse::<usize>())?;
    let trials = args.next().map_or(Ok(5), |r| r.parse::<usize>())?;
    if rows == 0 || trials == 0 || args.next().is_some() {
        return Err("expected BASE CANDIDATE [ROWS] [TRIALS] [--privacy MODE]".into());
    }
    let hash = std::env::var("SPLIFF_COMPOSITE_HASH").unwrap_or_else(|_| "sha256".into());
    let w = batch(Hash::parse(&hash)?, rows, false)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let engines = [Fleet::open(&names[0])?, Fleet::open(&names[1])?];
    let [input] = w.streams()[..] else {
        return Err("expected one compression table".into());
    };
    let spec = &w.srel.tables[0];
    let seed = replay_seed(&vk.vk_digest, blake3::hash(&w.statement).as_bytes(), 0);
    let run = |e: &dyn FusedTableEngine| e.prove_table_fused(0, spec, input, &seed, privacy);
    let reference = run(&CpuEngine::new());
    let digest = blake3::Hash::from(reference.panel_commitments_digest);
    let binding = cascade::replay_binding(&vk, &w.statement, std::slice::from_ref(&reference))
        .map_err(|e| format!("CPU reference: {e:?}"))?;
    println!(
        "{hash} rows={rows} wires={} panels={} digest={digest} privacy={privacy:?} transcript=unmasked",
        spec.num_wires, reference.num_panels
    );
    let mut times = [vec![], vec![]];
    let mut stages = [vec![], vec![]];
    let mut changed = w.statement.clone();
    changed.push(1);
    for trial in 0..=trials {
        for i in [trial % 2, 1 - trial % 2] {
            let fleet = &engines[i];
            #[cfg(target_os = "linux")]
            let load = {
                let uptime = std::process::Command::new("uptime").output()?;
                assert!(uptime.status.success());
                eprint!("{}", String::from_utf8_lossy(&uptime.stdout));
                std::fs::read_to_string("/proc/loadavg")?
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .parse::<f64>()?
            };
            #[cfg(not(target_os = "linux"))]
            let load = f64::NAN;
            let start = Instant::now();
            let state = run(fleet.backend());
            let stage_ms = start.elapsed().as_secs_f64() * 1e3;
            let mut proof = cascade::prove_folded(&vk, &w.statement, std::slice::from_ref(&state))
                .map_err(|e| format!("opening: {e:?}"))?;
            let total_ms = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(
                state.panel_commitments_digest,
                reference.panel_commitments_digest
            );
            assert_eq!(state.folded_b4_cm, reference.folded_b4_cm);
            assert_eq!(state.folded_z, reference.folded_z);
            state.telemetry.assert_no_reread_regression();
            assert!(
                proof.starts_with(PROOF_MAGIC)
                    && proof.len() < spliff_core::wire::direct_size_limit(1)
            );
            assert!(vk.verify_folded(&w.statement, &proof, &binding));
            assert!(!vk.masks_transcript(&proof));
            assert!(!vk.verify_folded(&changed, &proof, &binding));
            let parsed = spliff_core::SpliffProof::from_bytes(&proof).unwrap();
            assert!(parsed.needs_replay());
            let pos = proof.len() / 2;
            proof[pos] ^= 1;
            assert!(!vk.verify_folded(&w.statement, &proof, &binding));
            let counts = fleet.counts();
            assert!(
                counts.is_empty() || counts.values().sum::<usize>() == state.num_panels as usize
            );
            println!("trial={trial} engine={} stage1_ms={stage_ms:.3} total_ms={total_ms:.3} bytes={} load1={load} profile={:?} columns={} panels={counts:?}",names[i],proof.len(),parsed.profile,parsed.columns);
            if trial != 0 {
                times[i].push(total_ms);
                stages[i].push(stage_ms);
            }
        }
    }
    fn median(t: &mut [f64]) -> f64 {
        t.sort_unstable_by(f64::total_cmp);
        (t[(t.len() - 1) / 2] + t[t.len() / 2]) * 0.5
    }
    let totals = times.map(|mut t| median(&mut t));
    for i in 0..2 {
        println!(
            "median engine={} stage1_ms={:.3} total_ms={:.3}",
            names[i],
            median(&mut stages[i]),
            totals[i]
        );
    }
    println!("warm prover speedup={:.4}x", totals[0] / totals[1]);
    Ok(())
}
