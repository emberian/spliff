//! Warm engine, one discarded run. Independently median each wall/event column.
//! Report input preparation separately, and include it in the full wall time.
use spliff_apps::hashes::{self, Hash};
use spliff_core::{PrivacyMode, PROOF_MAGIC};
use spliff_cuda::CudaAmpereEngine;
use spliff_prover::try_prove_relation;
use spliff_verify::VerifierKey;
use std::time::Instant;

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn main() -> spliff_apps::Result<()> {
    let runs = std::env::var("RUNS").map_or(Ok(5), |s| s.parse::<usize>())?;
    if runs == 0 || runs % 2 == 0 {
        return Err("use an odd, positive RUNS".into());
    }
    let engine = CudaAmpereEngine::try_new()?;
    println!("hash,rows,wires,prep_ms,trace_ms,bmma_ms,b4_ms,fold_ms,digest_ms,prove_wall_ms,full_wall_ms,dtoh_bytes,proof_bytes,verify_ms,status");
    let mut incomplete = false;
    for (hash, n, bits) in [
        (Hash::Sha256, 16384, 20272),
        (Hash::Sha256, 65536, 20272),
        (Hash::Blake3, 16384, 15472),
        (Hash::Blake3, 65536, 15472),
        (Hash::Simon128, 65536, 0),
        (Hash::Keccak, 65536, 0),
    ] {
        let mut samples = [const { Vec::new() }; 9];
        let mut size = 0;
        let mut wires = 0;
        let mut bytes = 0;
        let mut status = "ok";
        for i in 0..=runs {
            let begin = Instant::now();
            let w = hashes::batch(hash, n, false)?;
            let prep = ms(begin);
            let table = &w.srel.tables[0];
            wires = table.num_wires;
            if wires > spliff_cpu::panel::MAX_WIDTH as u32 || table.constraints.is_empty() {
                status = "unsupported_relation";
                break;
            }
            let start = Instant::now();
            let proof = try_prove_relation(
                &engine,
                &w.srel,
                &w.statement,
                &w.streams(),
                PrivacyMode::ZkStructuralZeroSkip,
            );
            let prove = ms(start);
            let full = ms(begin);
            let t = engine.last_times();
            bytes = t.download_bytes;
            let proof = match proof {
                Ok(proof) => proof,
                Err(e) => {
                    if i == 0 {
                        eprintln!("{} {n} rejected by shared prover: {e:?}", hash.name());
                    }
                    status = "prover_rejected";
                    Vec::new()
                }
            };
            size = proof.len();
            let mut verify = 0.;
            if !proof.starts_with(PROOF_MAGIC) || size <= PROOF_MAGIC.len() + 64 {
                if status == "ok" {
                    status = "missing_receipt";
                }
            } else {
                let vk = VerifierKey::from_srel(w.srel);
                let start = Instant::now();
                if !vk.verify(&w.statement, &proof) {
                    return Err("receipt rejected".into());
                }
                verify = ms(start);
                let mut wrong = w.statement.clone();
                wrong.push(1);
                let mut broken = proof.clone();
                *broken.last_mut().unwrap() ^= 1;
                if vk.verify(&wrong, &proof) || vk.verify(&w.statement, &broken) {
                    return Err("verifier accepted changed statement or proof".into());
                }
                if size >= 40000 {
                    status = "oversize";
                }
            }
            if i > 0 {
                for (set, v) in samples.iter_mut().zip([
                    prep,
                    t.trace_ms,
                    t.gram_bin1_ms,
                    t.b4_ms,
                    t.fold_ms,
                    t.digest_ms,
                    prove,
                    full,
                    verify,
                ]) {
                    set.push(v);
                }
            }
        }
        let mut report = format!("{},{n},{wires}", hash.name());
        if samples[0].is_empty() {
            report.push_str(",,,,,,,,,,,");
        } else {
            let med = samples.map(|mut s| {
                s.sort_by(f64::total_cmp);
                s[runs / 2]
            });
            for v in &med[..8] {
                report.push_str(&format!(",{v:.4}"));
            }
            report.push_str(&format!(",{bytes}"));
            if matches!(status, "missing_receipt" | "prover_rejected") {
                report.push_str(",,");
            } else {
                report.push_str(&format!(",{size},{:.4}", med[8]));
            }
        }
        if bits != 0 && bits != wires {
            report.push_str(",noncompact+");
            incomplete = true;
        } else {
            report.push(',');
        }
        println!("{report}{status}");
        incomplete |= status != "ok";
    }
    if incomplete {
        return Err("incomplete proof suite, see status column".into());
    }
    Ok(())
}
