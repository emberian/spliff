//! The receipt crosses the serialized boundary without engine state.
use spliff_apps::hashes::{batch, Hash};
use spliff_core::{
    OneHotChunkSpec, PrivacyMode, SpliffProof, SrelBundle, TableSpec, TerminalProfile,
};
use spliff_cpu::CpuEngine;
use spliff_prover::{
    prove_b4_standalone_with_engine, try_prove_relation_with_profile, FoldedTableState,
    FusedTableEngine, ProveError, TableInputStream,
};
use spliff_verify::VerifierKey;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Device {
    calls: AtomicUsize,
    corrupt: bool,
}
impl FusedTableEngine for Device {
    fn name(&self) -> &'static str {
        "test-device"
    }
    fn accelerated_b4(&self) -> bool {
        true
    }
    fn commit_binary(
        &self,
        columns: &[Vec<u8>],
        chunks: &[OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        assert!(columns.len() <= 128);
        let mut cm = CpuEngine::new().commit_binary(columns, chunks, privacy)?;
        if self.calls.fetch_add(1, Ordering::Relaxed) == 0 && self.corrupt {
            cm[0] ^= 1;
        }
        Ok(cm)
    }
    fn prove_table_fused(
        &self,
        _: u16,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: &[u8; 32],
        _: PrivacyMode,
    ) -> FoldedTableState {
        panic!("legacy replay should never run")
    }
}

#[test]
fn folded_trace_failure_reaches_the_caller() {
    struct FailingTrace;
    impl FusedTableEngine for FailingTrace {
        fn name(&self) -> &'static str {
            "failing-trace"
        }
        fn trace_table(
            &self,
            _: &TableSpec,
            _: &dyn TableInputStream,
            _: PrivacyMode,
            _: &mut spliff_prover::stage1::TraceSink<'_>,
        ) -> Result<(), ProveError> {
            Err(ProveError::Entropy)
        }
        fn prove_table_fused(
            &self,
            _: u16,
            _: &TableSpec,
            _: &dyn TableInputStream,
            _: &[u8; 32],
            _: PrivacyMode,
        ) -> FoldedTableState {
            unreachable!()
        }
    }
    let w = batch(Hash::Simon128, 128, false).unwrap();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let result = spliff_prover::folded::prove_folded_standalone_with_engine(
        Some(&FailingTrace),
        &vk,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkConstantTime,
        TerminalProfile::ZeroAbortZk,
    );
    assert!(matches!(result, Err(ProveError::Entropy)));
}

#[test]
fn b4_standalone_ragged_and_device_dispatch() {
    let w = batch(Hash::Simon128, 1025, false).unwrap();
    let engine = Device {
        calls: AtomicUsize::new(0),
        corrupt: false,
    };
    let profile = TerminalProfile::ZeroAbortZk;
    let proof = try_prove_relation_with_profile(
        &engine,
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkConstantTime,
        profile,
    )
    .unwrap();
    assert!(engine.calls.load(Ordering::Relaxed) >= 8);
    let cpu = CpuEngine::new();
    let privacy = PrivacyMode::ZkConstantTime;
    let packed = if cpu.accelerated_b4() {
        try_prove_relation_with_profile(&cpu, &w.srel, &w.statement, &w.streams(), privacy, profile)
    } else {
        prove_b4_standalone_with_engine(
            &cpu,
            &VerifierKey::from_srel(w.srel.clone()),
            &w.statement,
            &w.streams(),
            privacy,
            profile,
        )
    }
    .unwrap();
    let mut p = SpliffProof::from_bytes(&proof).unwrap();
    let mut q = SpliffProof::from_bytes(&packed).unwrap();
    assert_eq!(p.columns, q.columns);
    // Fresh blinds change the stage-one root and the masked sumcheck.
    // Compare the public schedule and verify both complete receipts below.
    assert_eq!(p.tables.len(), q.tables.len());
    for (a, b) in p.tables.iter().zip(&mut q.tables) {
        assert_ne!(a.stage1_digest, b.stage1_digest);
        b.stage1_digest = a.stage1_digest;
    }
    assert_eq!(p.tables, q.tables);
    assert_eq!(p.sumcheck_rounds.len(), q.sumcheck_rounds.len());
    assert_ne!(p.sumcheck_rounds, q.sumcheck_rounds);
    assert_eq!(p.tables[0].num_panels, 2);
    assert_eq!(p.columns, 5);
    assert!(!p.needs_replay());
    assert_eq!(proof, p.to_bytes());
    let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
    assert!(vk.verify(&w.statement, &proof));
    assert!(vk.verify_single_table(&w.statement, &packed));
    p.tables[0].num_panels = 1;
    assert!(!vk.verify(&w.statement, &p.to_bytes()));
    p.tables[0].num_panels = 2;
    p.columns = 3;
    assert!(!vk.verify(&w.statement, &p.to_bytes()));
    let mut changed = proof;
    changed[73] = 7; // retired two-column B4 tag
    assert!(!vk.verify(&w.statement, &changed));
}

#[test]
fn b4_standalone_checks_engine_residues() {
    let w = batch(Hash::Sha256, 25, false).unwrap();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let engine = Device {
        calls: AtomicUsize::new(0),
        corrupt: true,
    };
    assert!(matches!(
        prove_b4_standalone_with_engine(
            &engine,
            &vk,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            TerminalProfile::ZeroAbortZk
        ),
        Err(ProveError::Bridge(
            spliff_prover::bridge::BridgeError::Residue { .. }
        ))
    ));
}
