//! Warm engine, one discarded run. Independently median each wall/event column.
//! Report input preparation separately, and include it in the full wall time.
mod common;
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
    match std::env::args().nth(1).as_deref() {
        Some("--panels") => return panels(&engine, runs),
        Some("--resident") => return resident(&engine),
        None => {}
        _ => return Err("expected --panels or --resident".into()),
    }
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

/// Replay has 256 flat projections. Standalone uses a separate 768-row tensor.
fn panels(engine: &CudaAmpereEngine, runs: usize) -> spliff_apps::Result<()> {
    const N: usize = 65536;
    println!("case,rows,wires,trace_ms,gram_bin1_ms,b4_commit_ms,fold_ms,digest_ms,wall_ms,upload_bytes,download_bytes,stream_syncs,event_syncs,digest");
    for name in ["sha256", "blake3", "keccak", "onehot"] {
        let w;
        let selector = common::OneHot(N as u64);
        let single = common::onehot();
        let (spec, stream) = if name == "onehot" {
            (
                &single.tables[0],
                &selector as &dyn spliff_prover::TableInputStream,
            )
        } else {
            w = hashes::batch(Hash::parse(name)?, N, false)?;
            (&w.srel.tables[0], w.streams()[0])
        };
        let run = || engine.try_prove_table(0, spec, stream, &[7; 32], PrivacyMode::default());
        let expected = run()?;
        let mut samples = [const { Vec::new() }; 6];
        for _ in 0..runs {
            let start = Instant::now();
            let got = run()?;
            let wall = ms(start);
            let t = engine.last_times();
            assert_eq!(
                expected.panel_commitments_digest,
                got.panel_commitments_digest
            );
            assert_eq!(expected.folded_z, got.folded_z);
            assert_eq!(expected.folded_b4_cm, got.folded_b4_cm);
            for (set, v) in samples.iter_mut().zip([
                t.trace_ms,
                t.gram_bin1_ms,
                t.b4_ms,
                t.fold_ms,
                t.digest_ms,
                wall,
            ]) {
                set.push(v);
            }
        }
        print!("{name},{N},{}", spec.num_wires);
        for mut sample in samples {
            sample.sort_by(f64::total_cmp);
            print!(",{:.6}", sample[runs / 2]);
        }
        let t = engine.last_times();
        println!(
            ",{},{},{},{},{}",
            t.upload_bytes,
            t.download_bytes,
            t.stream_syncs,
            t.event_syncs,
            blake3::Hash::from(expected.panel_commitments_digest)
        );
    }
    Ok(())
}

// Time the actual PM60 trace, Gram, images, projection and Z even when
// the resulting W0 exceeds the verifier limit. These fixed challenges
// are for profiling only. This path cannot emit a receipt.
fn resident(engine: &CudaAmpereEngine) -> spliff_apps::Result<()> {
    use spliff_core::{field::transform_ring60, Transcript};
    use spliff_prover::{
        stage1::{FoldedLayout, TensorBin1, BIN1_R, S1_BLOCK, S1_RANK},
        FusedTableEngine,
    };
    use spliff_verify::{
        links::fold::{alpha, Layout},
        pcs::{PcsKey, PCS_BLOCK},
    };
    const N: usize = 65536;
    let pcs = PcsKey::universal();
    let key: Vec<_> = (0..S1_RANK * S1_BLOCK)
        .map(|i| {
            let mut ring = pcs.inner[i / S1_BLOCK * PCS_BLOCK + i % S1_BLOCK];
            transform_ring60(&mut ring, true);
            ring
        })
        .collect();
    println!("case,rows,wires,k,bin1_r,w0_rings,trace_gram_wall_ms,images_wall_ms,project_wall_ms,fold_wall_ms");
    for name in ["sha256", "blake3", "keccak", "onehot"] {
        let w;
        let selector = common::OneHot(N as u64);
        let single = common::onehot();
        let (s, statement, streams) = if name == "onehot" {
            (
                &single,
                &[][..],
                vec![&selector as &dyn spliff_prover::TableInputStream],
            )
        } else {
            w = hashes::batch(Hash::parse(name)?, N, false)?;
            (&w.srel, w.statement.as_slice(), w.streams())
        };
        let layout = Layout::for_folded(s, vec![N], statement, false).ok_or("invalid layout")?;
        let fl = FoldedLayout::new(s, &layout).ok_or("invalid fold")?;
        let mut tr = Transcript::new(&[0; 32], &[1; 32]);
        let j = TensorBin1::new(&mut tr, fl.log_j).ok_or("invalid tensor")?;
        let a = alpha(&mut tr, fl.k);
        let begin = Instant::now();
        let mut state = engine
            .resident_fold(s, &fl, &streams, statement, PrivacyMode::default())
            .map_err(|e| format!("{name} trace {e:?}"))?;
        let trace = ms(begin);
        let begin = Instant::now();
        let images = state.images(&key).map_err(|e| format!("images {e:?}"))?;
        let commit = ms(begin);
        assert_eq!(
            images[0].len(),
            fl.sb_cnt[0] * S1_RANK * fl.c_panels(0) * fl.k
        );
        drop(images);
        let begin = Instant::now();
        let (y, g) = state.project(&j).map_err(|e| format!("project {e:?}"))?;
        let project = ms(begin);
        assert_eq!(y.len(), BIN1_R * fl.k);
        assert_eq!(g.len(), fl.k * (fl.k + 1) / 2);
        let begin = Instant::now();
        let z = state.fold(&a).map_err(|e| format!("fold {e:?}"))?;
        let fold = ms(begin);
        assert_eq!(z[0].len(), fl.p_cnt[0] * s.tables[0].num_wires as usize);
        println!(
            "{name},{N},{},{},{BIN1_R},{},{trace:.6},{commit:.6},{project:.6},{fold:.6}",
            s.tables[0].num_wires, fl.k, fl.w0_total
        );
    }
    Ok(())
}
