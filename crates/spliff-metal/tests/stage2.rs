//! Run one application at a time with --features stage2-tests and --ignored.
#![cfg(all(target_os = "macos", feature = "stage2-tests"))]

use spliff_apps::{hashes, rv64im, Witness};
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile, E4};
use spliff_cpu::CpuEngine;
use spliff_metal::MetalAmxEngine;
use spliff_prover::{
    stage1::*, try_prove_relation_with_profile, FoldedTableState, FusedTableEngine, ProveError,
    TableInputStream,
};
use spliff_verify::{profile, VerifierKey};
use std::sync::atomic::{AtomicUsize, Ordering};

// Keep the same Metal stage one and legacy stripe implementation for
// both timings. Count accepted layers so a silent fallback fails the test.
struct Run<'a> {
    metal: &'a MetalAmxEngine,
    baseline: bool,
    layers: AtomicUsize,
}

impl FusedTableEngine for Run<'_> {
    fn name(&self) -> &'static str {
        self.metal.name()
    }
    fn accelerated_b4(&self) -> bool {
        true
    }
    fn prove_table_fused(
        &self,
        i: u16,
        s: &spliff_core::TableSpec,
        stream: &dyn TableInputStream,
        seed: &[u8; 32],
        p: PrivacyMode,
    ) -> FoldedTableState {
        self.metal.prove_table_fused(i, s, stream, seed, p)
    }
    fn resident_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        stmt: &[u8],
        p: PrivacyMode,
    ) -> Result<Box<dyn ResidentFold + 'a>, ProveError> {
        self.metal.resident_fold(s, fl, streams, stmt, p)
    }
    fn resident_b4_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        stmt: &[u8],
        p: PrivacyMode,
    ) -> Result<Box<dyn ResidentFold + 'a>, ProveError> {
        self.metal.resident_b4_fold(s, fl, streams, stmt, p)
    }
    fn trace_table(
        &self,
        s: &spliff_core::TableSpec,
        stream: &dyn TableInputStream,
        p: PrivacyMode,
        sink: &mut TraceSink<'_>,
    ) -> Result<(), ProveError> {
        self.metal.trace_table(s, stream, p, sink)
    }
    fn packed_b4(
        &self,
        fl: &FoldedLayout,
        words: &[u64],
        p: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        self.metal.packed_b4(fl, words, p)
    }
    fn radix4_blocks(
        &self,
        key: &[[u64; 128]],
        digits: &[i8],
        p: PrivacyMode,
    ) -> Result<Vec<BlockSpectrum>, ProveError> {
        self.metal.radix4_blocks(key, digits, p)
    }
    fn resident_digits(
        &self,
        source: DigitSource<'_>,
        width: usize,
        p: PrivacyMode,
    ) -> Result<Box<dyn DigitsHandle + '_>, ProveError> {
        if self.baseline {
            return Err(ProveError::Unsupported);
        }
        let h = self.metal.resident_digits(source, width, p)?;
        self.layers.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(Resident(h)))
    }
}

// A layer can be accepted at preparation and still fall back later.
// The four application cases must finish without materializing host digits.
struct Resident<'a>(Box<dyn DigitsHandle + 'a>);

impl DigitsHandle for Resident<'_> {
    fn download(&self, _: &mut [i8]) -> Result<(), ProveError> {
        panic!("unexpected CPU digit fallback");
    }

    fn blocks(&self, key: &[[u64; 128]]) -> Result<Vec<BlockSpectrum>, ProveError> {
        self.0.blocks(key)
    }

    fn upper_blocks(
        &self,
        key: &[[u64; 128]],
        rings: &[[i32; 64]],
    ) -> Result<Vec<BlockSpectrum>, ProveError> {
        self.0.upper_blocks(key, rings)
    }

    fn partials(&self, weights: &[E4]) -> Result<Vec<[E4; 64]>, ProveError> {
        self.0.partials(weights)
    }

    fn fold(&self, coins: &[[i8; 64]], out: &mut [[i64; 64]]) -> Result<(), ProveError> {
        self.0.fold(coins, out)
    }

    fn range(&self, weights: Radix4Weights<'_>) -> Result<Box<dyn DigitRange + '_>, ProveError> {
        self.0.range(weights)
    }
}

fn check(w: Witness) {
    let metal = MetalAmxEngine::try_new().unwrap();
    let cpu = CpuEngine::new();
    let privacy = PrivacyMode::ZkStructuralZeroSkip;
    let tag = TerminalProfile::ZeroAbortZk;
    let streams = w.streams();
    let vk = VerifierKey::from_srel(w.srel.clone());
    // Hiding receipts use independent randomness. Compare deterministic
    // replay outputs for each table and verify the standalone opening.
    for (i, (spec, stream)) in w.srel.tables.iter().zip(&streams).enumerate() {
        let run = |engine: &dyn FusedTableEngine| {
            engine.prove_table_fused(i as u16, spec, *stream, &[17; 32], privacy)
        };
        let reference = run(&cpu);
        let got = run(&metal);
        assert_eq!(
            got.panel_commitments_digest,
            reference.panel_commitments_digest
        );
        assert!(got.folded_b4_cm == reference.folded_b4_cm);
        assert!(got.folded_z == reference.folded_z);
    }
    let run = Run {
        metal: &metal,
        baseline: std::env::var_os("SPLIFF_METAL_BASELINE").is_some(),
        layers: AtomicUsize::new(0),
    };
    profile::take();
    let mut proof =
        try_prove_relation_with_profile(&run, &w.srel, &w.statement, &streams, privacy, tag)
            .unwrap();
    for (name, time) in profile::take() {
        eprintln!("{name} ms={:.3}", time.as_secs_f64() * 1000.);
    }
    assert!(matches!(
        SpliffProof::from_bytes(&proof).unwrap().columns,
        3 | 5
    ));
    assert!(vk.verify_hiding(&w.statement, &proof, tag));
    for i in 0..25 {
        let j = (proof.len() - 1) * i / 24;
        proof[j] ^= 1 << (i % 8);
        assert!(!vk.verify_hiding(&w.statement, &proof, tag));
        proof[j] ^= 1 << (i % 8);
    }
    let layers = run.layers.load(Ordering::Relaxed);
    assert_eq!(layers == 0, run.baseline);
    eprintln!(
        "{} panels match, resident_layers={layers}, verified, rejected 25/25",
        w.srel.name
    );
}

#[test]
#[ignore = "full Metal proof"]
fn blake3_64k() {
    check(hashes::batch(hashes::Hash::Blake3, 65536, false).unwrap());
}

#[test]
#[ignore = "full Metal proof"]
fn sha256_64k() {
    check(hashes::batch(hashes::Hash::Sha256, 65536, false).unwrap());
}

#[test]
#[ignore = "full Metal proof"]
fn rv_sha256() {
    check(rv64im::execute("sha256", 65536).unwrap());
}

#[test]
#[ignore = "full Metal proof"]
fn state_rollup() {
    use rv64im::rollup::{execute, Chain};
    check(execute(Chain::example(1024).unwrap()).unwrap().witness);
}
