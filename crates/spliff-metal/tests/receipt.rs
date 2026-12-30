//! Exercise the shared prover/reader as well as the hardware boundary.
use spliff_core::{srel::SparseRow, BitSliceOp::*, PrivacyMode, SrelBundle, TableSpec};
use spliff_cpu::CpuEngine;
use spliff_prover::{try_prove_relation, FusedTableEngine, TableInputStream};
use spliff_verify::VerifierKey;

struct AndRows;
impl TableInputStream for AndRows {
    fn total_rows(&self) -> u64 {
        65
    }
    fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
        for j in 0..n {
            for k in 0..2 {
                h[k * n.div_ceil(32) + j / 32] |=
                    (((start as u32 + j as u32) >> k) & 1) << (j % 32);
            }
        }
    }
}

#[test]
fn verify_two_packed_columns() {
    let table = TableSpec {
        name: "and".into(),
        num_wires: 5,
        num_hints: 2,
        public_ties: 0,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
        forward_schedule: vec![
            Hint {
                dst: 2,
                hint_idx: 0,
            },
            Hint {
                dst: 3,
                hint_idx: 1,
            },
            And { dst: 4, a: 2, b: 3 },
        ],
    };
    let relation = SrelBundle {
        name: "two columns".into(),
        tables: vec![table],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let vk = VerifierKey::from_srel(relation.clone());
    let statement = b"packed AND";
    let check = |engine: &dyn FusedTableEngine| {
        // Exercise the engine even when the prover selects the direct route.
        let mut seen = 0;
        engine
            .trace_table(
                &relation.tables[0],
                &AndRows,
                PrivacyMode::ZkConstantTime,
                &mut |rows, pack, words| {
                    assert_eq!((rows, pack), (65, 64));
                    assert_eq!(words.len(), 2 * 16);
                    assert_eq!(words[16], 2);
                    assert!(words[17..].iter().all(|&x| x == 0));
                    seen += rows;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(seen, 65);
        let mut receipt = try_prove_relation(
            engine,
            &relation,
            statement,
            &[&AndRows],
            PrivacyMode::ZkConstantTime,
        )
        .unwrap();
        assert!(vk.verify(statement, &receipt), "{}", engine.name());
        assert!(!vk.verify(b"different", &receipt));
        let last = receipt.last_mut().unwrap();
        *last ^= 1;
        assert!(!vk.verify(statement, &receipt));
    };
    check(&CpuEngine::new());
    #[cfg(target_os = "macos")]
    check(&spliff_metal::MetalAmxEngine::try_new().unwrap());
}
