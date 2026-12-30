//! Exercise the two-gate fixture used by Spliff.WholeSystemSecurity.
#![cfg(all(feature = "std", not(target_family = "wasm")))]

use spliff_core::{
    srel::SparseRow,
    BitSliceOp, PrivacyMode, SpliffProof, SrelBundle, TableSpec,
    TerminalProfile::{CompactZk, StatisticalLhlZk, ZeroAbortZk},
};
use spliff_cpu::CpuEngine;
use spliff_prover::{
    folded::prove_folded_standalone, prove_b4_standalone_with_engine,
    try_prove_relation_with_profile, TableInputStream,
};
use spliff_verify::VerifierKey;

struct TruthTable(u64);

impl TableInputStream for TruthTable {
    fn total_rows(&self) -> u64 {
        self.0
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
    let privacy = PrivacyMode::ZkConstantTime;
    // Exercise a complete panel and partial panels on both sides of 64.
    for (profile, rows) in [(CompactZk, 64), (ZeroAbortZk, 63), (StatisticalLhlZk, 65)] {
        let input = TruthTable(rows);
        let inputs: &[&dyn TableInputStream] = &[&input];
        let mut stmt = b"SPLIFF-APP\x01".to_vec();
        stmt.extend_from_slice(&(vk.srel.name.len() as u32).to_le_bytes());
        stmt.extend_from_slice(vk.srel.name.as_bytes());
        stmt.extend_from_slice(&0u64.to_le_bytes());
        let offset = stmt.len();
        stmt.extend_from_slice(&rows.to_le_bytes());
        let mut shorter = stmt.clone();
        shorter[offset..].copy_from_slice(&(rows - 1).to_le_bytes());
        let direct =
            try_prove_relation_with_profile(&cpu, &vk.srel, &stmt, inputs, privacy, profile)
                .unwrap();
        let pm60 = prove_folded_standalone(&vk, &stmt, inputs, profile).unwrap();
        let b4 =
            prove_b4_standalone_with_engine(&cpu, &vk, &stmt, inputs, privacy, profile).unwrap();
        for (columns, bytes) in [(1, direct), (3, pm60), (5, b4)] {
            let proof = SpliffProof::from_bytes(&bytes).unwrap();
            assert_eq!(proof.columns, columns);
            assert_eq!(proof.profile, profile);
            assert_eq!(proof.tables[0].active_rows, rows);
            assert!(vk.verify_with_profile(&stmt, &bytes, profile));
            assert!(!vk.verify_with_profile(&shorter, &bytes, profile));
        }
    }
}
