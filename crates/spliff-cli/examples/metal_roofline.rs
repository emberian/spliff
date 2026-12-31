//! Warm, verified Stage 1 and standalone timings on the same hash fixtures.
//! Run without SPLIFF_SREL_DIR to select full Keccak permutations.
//! Arguments: case, odd trial count, fused rows, standalone rows, optional
//! engine. By default standalone runs Metal, metal+cpu and a CPU control.
use spliff_apps::hashes::{batch, compression_batch, Hash};
use spliff_core::{
    BitSliceOp, OneHotChunkSpec, PrivacyMode, SpliffProof, TableSpec, TerminalProfile,
};
use spliff_cpu::CpuEngine;
use spliff_ffi::fleet::Fleet;
use spliff_prover::{
    folded::prove_folded_standalone_with_engine, prove_b4_standalone_with_engine, FusedTableEngine,
    TableInputStream,
};
use spliff_verify::VerifierKey;
use std::time::Instant;

struct Pointers(usize);
impl TableInputStream for Pointers {
    fn total_rows(&self) -> u64 {
        self.0 as u64
    }
    fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], hints: &mut [u32]) {
        for i in 0..n {
            let pos = ((start as usize + i) * 977) & 4095;
            hints[pos * n.div_ceil(32) + i / 32] |= 1 << (i % 32);
        }
    }
}

fn measure(name: &str, trials: usize, mut sample: impl FnMut() -> f64) {
    let mut values = Vec::new();
    for trial in 0..=trials {
        eprintln!("start {name} trial={trial}");
        let ms = sample();
        eprintln!("sample {name} trial={trial} ms={ms:.6}");
        if trial != 0 {
            values.push(ms);
        }
    }
    values.sort_unstable_by(f64::total_cmp);
    eprintln!("median {name} ms={:.6}", values[trials / 2]);
}

fn fused(name: &str, spec: &TableSpec, stream: &dyn TableInputStream, trials: usize, engine: &str) {
    let run = |e: &dyn FusedTableEngine| {
        e.prove_table_fused(0, spec, stream, &[79; 32], PrivacyMode::default())
    };
    let fleet = Fleet::open(engine).unwrap();
    let expected = run(&CpuEngine::new());
    eprintln!(
        "reference {name} wires={} rows={} panels={} digest={}",
        spec.num_wires,
        stream.total_rows(),
        expected.num_panels,
        blake3::Hash::from(expected.panel_commitments_digest)
    );
    measure(&format!("{name} {engine}"), trials, || {
        let t = Instant::now();
        let got = run(fleet.backend());
        let ms = t.elapsed().as_secs_f64() * 1000.;
        assert_eq!(
            got.panel_commitments_digest,
            expected.panel_commitments_digest
        );
        assert!(got.folded_b4_cm == expected.folded_b4_cm && got.folded_z == expected.folded_z);
        got.telemetry.assert_no_reread_regression();
        eprintln!(
            "trace_ms={:.6} workers={:?}",
            got.telemetry.trace_ms,
            fleet.counts()
        );
        ms
    });
}

fn main() {
    let mut args = std::env::args().skip(1);
    let case = args.next().unwrap_or_else(|| "all".into());
    let trials: usize = args.next().map_or(3, |s| s.parse().unwrap());
    let rows: usize = args.next().map_or(65536, |s| s.parse().unwrap());
    let standalone: usize = args.next().map_or(1024, |s| s.parse().unwrap());
    let engine = args.next();
    let panel_engine = engine.as_deref().unwrap_or("metal");
    assert!(
        matches!(
            case.as_str(),
            "all"
                | "fused"
                | "sha256"
                | "blake3"
                | "keccak"
                | "onehot"
                | "standalone"
                | "b4"
                | "pm60"
        ),
        "unknown benchmark {case}"
    );
    assert!(trials % 2 == 1 && rows > 0 && standalone > 0 && args.next().is_none());
    assert_eq!(PrivacyMode::default(), PrivacyMode::ZkStructuralZeroSkip);
    let selected = |name| case == "all" || case == name;
    for hash in [Hash::Sha256, Hash::Blake3, Hash::Keccak] {
        if selected(hash.name()) || case == "fused" {
            let w = if hash == Hash::Keccak {
                batch(hash, rows, false)
            } else {
                compression_batch(hash, rows, false)
            }
            .unwrap();
            let streams = w.streams();
            assert_eq!(streams[0].total_rows(), rows as u64);
            fused(
                hash.name(),
                &w.srel.tables[0],
                streams[0],
                trials,
                panel_engine,
            );
        }
    }
    if selected("onehot") || case == "fused" {
        let spec = TableSpec {
            name: "onehot".into(),
            num_wires: 8192,
            num_hints: 4096,
            public_ties: 0,
            constraints: vec![],
            onehot_chunks: vec![OneHotChunkSpec {
                base_wire: 4096,
                log_width: 12,
            }],
            forward_schedule: (0..4096)
                .map(|hint_idx| BitSliceOp::Hint {
                    dst: 4096 + hint_idx,
                    hint_idx,
                })
                .collect(),
        };
        fused("onehot", &spec, &Pointers(rows), trials, panel_engine);
    }
    if selected("standalone") || matches!(&*case, "b4" | "pm60") {
        let w = compression_batch(Hash::Sha256, standalone, false).unwrap();
        let streams = w.streams();
        let vk = VerifierKey::from_srel(w.srel.clone());
        let profile = TerminalProfile::ZeroAbortZk;
        let mode = PrivacyMode::default();
        let engines: &[&str] = if engine.is_some() {
            std::slice::from_ref(&panel_engine)
        } else {
            &["metal", "metal+cpu", "cpu"]
        };
        for &name in engines {
            let fleet = Fleet::open(name).unwrap();
            for (kind, columns) in [("b4", 5), ("pm60", 3)] {
                if !(selected(kind) || case == "standalone") {
                    continue;
                }
                measure(
                    &format!("{kind} {name} rows={standalone}"),
                    if name == "cpu" && engine.is_none() {
                        1
                    } else {
                        trials
                    },
                    || {
                        let t = Instant::now();
                        let proof = if columns == 5 {
                            prove_b4_standalone_with_engine(
                                fleet.backend(),
                                &vk,
                                &w.statement,
                                &streams,
                                mode,
                                profile,
                            )
                        } else {
                            prove_folded_standalone_with_engine(
                                Some(fleet.backend()),
                                &vk,
                                &w.statement,
                                &streams,
                                mode,
                                profile,
                            )
                        }
                        .unwrap();
                        let ms = t.elapsed().as_secs_f64() * 1000.;
                        let receipt = SpliffProof::from_bytes(&proof).unwrap();
                        assert_eq!(receipt.columns, columns);
                        assert!(!receipt.needs_replay());
                        assert!(vk.verify(&w.statement, &proof));
                        assert!(vk.verify_hiding(&w.statement, &proof, profile));
                        ms
                    },
                );
            }
        }
    }
}
