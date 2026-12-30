//! Exercise the two-gate fixture used by Spliff.WholeSystemSecurity.
#![cfg(all(feature = "std", not(target_family = "wasm")))]

use spliff_core::{
    srel::SparseRow, BitSliceOp, PrivacyMode, SpliffProof, SrelBundle, TableSpec,
    TerminalProfile::CompactZk,
};
use spliff_cpu::CpuEngine;
use spliff_prover::{
    folded::prove_folded_standalone, prove_b4_standalone_with_engine,
    try_prove_relation_with_profile, TableInputStream,
};
use spliff_verify::VerifierKey;

struct TruthTable;

impl TableInputStream for TruthTable {
    fn total_rows(&self) -> u64 {
        64
    }

    fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], hints: &mut [u32]) {
        for wire in 0..2 {
            for i in 0..count {
                let bit = ((start + i as u64) >> wire) & 1;
                hints[wire * count.div_ceil(32) + i / 32] |= (bit as u32) << (i % 32);
            }
        }
    }
}

#[test]
fn honest_and_and_virtual_xor() {
    let vk = VerifierKey::from_srel(SrelBundle {
        name: "and-xor".into(),
        tables: vec![TableSpec {
            name: "truth-table".into(),
            num_wires: 5,
            public_ties: 0,
            num_hints: 2,
            onehot_chunks: vec![],
            constraints: vec![
                SparseRow::product(vec![(4, 1)], 2, 3),
                SparseRow::affine_bit(vec![(2, 1), (3, 1), (4, -2)]),
            ],
            forward_schedule: vec![
                BitSliceOp::Hint {
                    dst: 2,
                    hint_idx: 0,
                },
                BitSliceOp::Hint {
                    dst: 3,
                    hint_idx: 1,
                },
                BitSliceOp::And { dst: 4, a: 2, b: 3 },
            ],
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    });
    let cpu = CpuEngine::scalar();
    let stmt = b"and-xor";
    let privacy = PrivacyMode::ZkConstantTime;
    let inputs: &[&dyn TableInputStream] = &[&TruthTable];
    let direct =
        try_prove_relation_with_profile(&cpu, &vk.srel, stmt, inputs, privacy, CompactZk).unwrap();
    let pm60 = prove_folded_standalone(&vk, stmt, inputs, CompactZk).unwrap();
    let b4 = prove_b4_standalone_with_engine(&cpu, &vk, stmt, inputs, privacy, CompactZk).unwrap();
    for (columns, bytes) in [(1, direct), (3, pm60), (5, b4)] {
        let proof = SpliffProof::from_bytes(&bytes).unwrap();
        assert_eq!(proof.columns, columns);
        assert_eq!(proof.tables[0].active_rows, 64);
        assert!(vk.verify_with_profile(stmt, &bytes, CompactZk));
        assert!(!vk.verify_with_profile(b"different", &bytes, CompactZk));
    }
}
