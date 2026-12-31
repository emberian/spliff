//! Regression checks for the deployed parameters and receipt boundary.
//! These tests check implementation invariants. They do not estimate attack costs.
#![cfg(all(feature = "std", not(target_family = "wasm")))]

use spliff_core::{
    b4, codec,
    srel::SparseRow,
    wire::TIES,
    BitSliceOp, PrivacyMode, SpliffProof, SrelBundle, TableSpec,
    TerminalProfile::{self, *},
    B4_N, B4_P1, B4_P2, B4_RANK, P60, PM60_D, PM60_RANK, PM60_SLOTS, PROOF_MAGIC,
};
use spliff_cpu::CpuEngine;
use spliff_prover::{
    cascade::{prove_folded_with_profile, replay_binding},
    folded::prove_folded_standalone,
    prove_b4_standalone_with_engine, try_prove_relation_with_profile, FusedTableEngine,
    TableInputStream,
};
use spliff_verify::{b4_folded, folded, hop, pcs, sumcheck, VerifierKey};

const PROFILES: [TerminalProfile; 4] =
    [CompactZk, ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72];
const MODE_BYTE: usize = PROOF_MAGIC.len() + 2 * 32 + 1;
const STATEMENT: &[u8] = b"whole-system-lock";
const PRIVACY: PrivacyMode = PrivacyMode::ZkConstantTime;

struct Rows;
impl TableInputStream for Rows {
    fn total_rows(&self) -> u64 {
        64
    }
    fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], hints: &mut [u32]) {
        for i in 0..count {
            for bit in 0..2 {
                let v = (start + i as u64) >> bit & 1;
                hints[bit * count.div_ceil(32) + i / 32] |= (v as u32) << (i % 32);
            }
        }
    }
}

fn relation() -> SrelBundle {
    SrelBundle {
        name: "rank-lock".into(),
        tables: vec![TableSpec {
            name: "and".into(),
            num_wires: 5,
            public_ties: 0,
            num_hints: 2,
            onehot_chunks: vec![],
            constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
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
    }
}

#[test]
fn deployed_key_shapes() {
    assert_eq!((B4_P1, B4_P2), (2_013_265_921, 2_130_706_433));
    assert_eq!((B4_RANK, B4_N, b4::IMAGE), (6, 256, 3072));
    let s = relation();
    for n in [1, 32, 64, 128, 255, 256, 257, 512, 1024, 1025] {
        let (layout, shape) = b4_folded::layout(&s, n, STATEMENT).unwrap();
        assert_eq!(spliff_core::b4_rank_for_k(layout.k), 6);
        assert_eq!(shape.rank(), 6);
        assert_eq!(shape.image_words(), b4::IMAGE);
        assert_eq!(shape.rings() * PM60_D, b4::IMAGE);
    }
    assert_eq!(P60, (1u64 << 60) - 399);
    assert_eq!((PM60_D, PM60_SLOTS, PM60_RANK, TIES), (64, 8, 26, 3));
    assert_eq!(
        (folded::S1_RANK, pcs::PCS_RANK, pcs::PCS_BLOCK),
        (12, 12, 2048)
    );
    assert_eq!(pcs::PCS_GAMMA, pcs::PCS_DIGITS * pcs::PCS_RANK);
    assert_eq!(pcs::layers::BLIND, 377);
    assert_eq!(pcs::layers::LEAF_WIDTH, 1140);
    assert_eq!((pcs::layers::MAX_WIDTH, pcs::layers::COLUMN), (8192, 1024));
    for (i, p) in PROFILES.into_iter().enumerate() {
        assert_eq!(pcs::layers::blind_rings(p), [64, 64, 377, 377][i]);
        assert_eq!(
            1152 + sumcheck::bank_width(p, 0, false),
            [1188, 1190, 1230, 1230][i]
        );
    }
    let vk = VerifierKey::from_srel(s);
    let key = vk.pcs_key();
    assert_eq!(key.inner.len(), pcs::PCS_RANK * pcs::PCS_BLOCK);
    // Exercise the final input and output rows of the actual shared PCS matrix.
    for width in [
        folded::S1_BLOCK,
        pcs::PCS_BLOCK,
        pcs::PCS_LEAF_MAX,
        4096,
        8192,
    ] {
        let mut x = vec![[0; PM60_D]; width];
        x[width - 1][0] = 1;
        spliff_core::transform_ring60(&mut x[width - 1], false);
        let image = key.commit_block_coeff(&x);
        for (row, actual) in image.iter().enumerate() {
            let (slots, stride) = key.slots_for_width(width);
            assert_eq!(
                &slots[row * stride..][..pcs::PCS_BLOCK],
                &key.inner[row * pcs::PCS_BLOCK..][..pcs::PCS_BLOCK]
            );
            let mut expected = slots[row * stride + width - 1];
            spliff_core::transform_ring60(&mut expected, true);
            assert_eq!(*actual, expected);
        }
    }
    let direct_stride = vk.terminal_key_slots.len() / PM60_RANK;
    let folded_key = vk.folded_terminal_key();
    let folded_stride = folded_key.len() / PM60_RANK;
    // The eager direct key must be an exact column-wise prefix of the full folded key.
    for row in 0..PM60_RANK {
        assert_eq!(
            vk.terminal_key_slots[row * direct_stride..row * direct_stride + direct_stride],
            folded_key[row * folded_stride..row * folded_stride + direct_stride]
        );
    }
    assert_eq!(hop::coordinate_limit(1), 13_312);
    assert_eq!(hop::coordinate_limit(2), 13_312);
    for p in PROFILES {
        let width = pcs::layers::LEAF_WIDTH
            + pcs::layers::LEAF_LOW_RINGS
            + sumcheck::bank_width(p, 0, false);
        assert!(width > direct_stride && width <= folded_stride);
        assert!(std::ptr::eq(vk.terminal_key_for_width(width), folded_key));
        assert!(
            folded_stride
                >= pcs::PCS_LEAF_MAX + pcs::PCS_ULO_RINGS + sumcheck::bank_width(p, 0, false)
        );
        assert!(direct_stride >= hop::MULTI / PM60_D + sumcheck::bank_width(p, 32, false));
    }
}

#[test]
fn profile_tags_and_hint_indices() {
    for (i, (p, (rank, salt, k))) in PROFILES
        .into_iter()
        .zip([(22, 24, 24), (24, 26, 25), (26, 78, 26), (26, 78, 26)])
        .enumerate()
    {
        assert_eq!(TerminalProfile::from_tag(i as u8 + 1), Some(p));
        assert_eq!((p.rank(), p.secret_rings()), (rank, salt));
        assert_eq!((p.rice(0), p.rice(1)), (k, k));
        assert_eq!((p.rice(3), p.rice(5)), (26, 26));
        let mut base = vec![[0; PM60_D]; rank];
        let mut target = base.clone();
        target[rank - 1][PM60_D - 1] = 3;
        let hint = codec::pack_hint(&base, &target, k + 2).unwrap();
        assert_eq!(hint.len(), rank * 8 + 4);
        assert!(codec::split_hint(&hint[..hint.len() - 1], rank).is_none());
        codec::use_hint(&mut base, &hint, k + 2).unwrap();
        assert_eq!(base, target);
    }
    for tag in 5..=u8::MAX {
        assert!(TerminalProfile::from_tag(tag).is_none());
    }
    assert!(TerminalProfile::from_tag(0).is_none());
    assert!(codec::split_hint(&[0; 256], PM60_RANK + 1).is_none());
}

fn check(vk: &VerifierKey, bytes: &[u8], p: TerminalProfile, columns: u8) {
    let mut proof = SpliffProof::from_bytes(bytes).unwrap();
    eprintln!("{p:?} tag {columns} {} bytes", bytes.len());
    assert_eq!((proof.profile, proof.columns), (p, columns));
    assert_eq!(
        vk.masks_transcript(&bytes[..=MODE_BYTE]),
        matches!(columns, 1 | 3 | 5)
    );
    assert!(!vk.masks_transcript(&bytes[..MODE_BYTE]));
    assert_eq!(proof.root_commitment.len(), p.rank());
    assert_eq!(proof.to_bytes(), bytes);
    assert!(
        vk.verify_with_profile(STATEMENT, bytes, p),
        "{p:?} mode {columns}"
    );
    assert!(!vk.verify(b"wrong statement", bytes));
    for other in PROFILES {
        if p != other {
            assert!(!vk.verify_with_profile(STATEMENT, bytes, other));
        }
    }
    let mut changed = bytes.to_vec();
    for retired in [1, 3, 5, 7, 255] {
        changed[MODE_BYTE] = retired;
        assert!(!vk.masks_transcript(&changed));
        assert!(SpliffProof::from_bytes(&changed).is_none());
        assert!(!vk.verify(STATEMENT, &changed));
    }
    if columns == 1 {
        let t = &proof.tables[0];
        assert_eq!(
            (t.num_panels, t.pack_rows, t.stage1_digest),
            (1, 1, [0; 32])
        );
    }
    if columns >= 3 {
        let opening = vk.verify_folded_opening(STATEMENT, bytes, p).unwrap();
        let n = opening.response.len();
        assert_eq!(opening.bound_sq, (2 * n as u128) << (2 * p.rice(columns)));
        assert!(opening.norm_sq <= opening.bound_sq);
        proof.cascade_commitments.last_mut().unwrap()[0] ^= 1;
        assert!(!vk.verify(STATEMENT, &proof.to_bytes()));
        proof.cascade_commitments.last_mut().unwrap()[0] ^= 1;
    }
    proof.root_commitment[p.rank() - 1][PM60_D - 1] ^= 1;
    assert!(!vk.verify(STATEMENT, &proof.to_bytes()));
    proof.root_commitment[p.rank() - 1][PM60_D - 1] ^= 1;
    proof.rice_response[0] ^= 1;
    assert!(!vk.verify(STATEMENT, &proof.to_bytes()));
}

#[test]
fn standalone_profiles_and_receipt_rejection() {
    let vk = VerifierKey::from_srel(relation());
    let cpu = CpuEngine::scalar();
    for p in PROFILES {
        let direct =
            try_prove_relation_with_profile(&cpu, &vk.srel, STATEMENT, &[&Rows], PRIVACY, p)
                .unwrap();
        check(&vk, &direct, p, 1);
        let pm60 = prove_folded_standalone(&vk, STATEMENT, &[&Rows], p).unwrap();
        check(&vk, &pm60, p, 3);
        let b4 =
            prove_b4_standalone_with_engine(&cpu, &vk, STATEMENT, &[&Rows], PRIVACY, p).unwrap();
        check(&vk, &b4, p, 5);
    }
}

#[test]
fn replay_requires_an_independent_binding() {
    let vk = VerifierKey::from_srel(relation());
    let states =
        [CpuEngine::scalar().prove_table_fused(0, &vk.srel.tables[0], &Rows, &[7; 32], PRIVACY)];
    let binding = replay_binding(&vk, STATEMENT, &states).unwrap();
    let pinned = VerifierKey::from_srel(relation()).with_fold_binding(binding);
    let ordinary = try_prove_relation_with_profile(
        &CpuEngine::scalar(),
        &vk.srel,
        STATEMENT,
        &[&Rows],
        PRIVACY,
        CompactZk,
    )
    .unwrap();
    assert!(vk.verify_single_table(STATEMENT, &ordinary));
    assert!(!pinned.verify_single_table(STATEMENT, &ordinary));
    let standalone = prove_folded_standalone(&vk, STATEMENT, &[&Rows], CompactZk).unwrap();
    let mut decoded = SpliffProof::from_bytes(&standalone).unwrap();
    assert!(folded::verify(&vk, STATEMENT, &decoded).is_some());
    assert!(folded::verify(&vk, b"other", &decoded).is_none());
    assert!(folded::verify(&pinned, STATEMENT, &decoded).is_none());
    decoded.root_commitment[0][0] |= 1 << 42;
    assert!(folded::verify(&vk, STATEMENT, &decoded).is_none());
    decoded.root_commitment[0][0] ^= 1 << 42;
    decoded.cascade_commitments[0][0] |= 1 << 32;
    assert!(folded::verify(&vk, STATEMENT, &decoded).is_none());
    for p in PROFILES {
        let bytes = prove_folded_with_profile(&vk, STATEMENT, &states, p).unwrap();
        assert!(!vk.verify(STATEMENT, &bytes));
        check(&pinned, &bytes, p, 0);
    }
}

#[test]
fn pair_opens_two_device_rows_under_one_root() {
    struct Pair;
    impl TableInputStream for Pair {
        fn total_rows(&self) -> u64 {
            2
        }
        fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], hints: &mut [u32]) {
            for (j, plane) in hints.iter_mut().enumerate() {
                for i in 0..count {
                    *plane |= ((start as usize + i + j) as u32 & 1) << i;
                }
            }
        }
    }
    let mut s = relation();
    let t = &mut s.tables[0];
    t.num_wires = 64;
    t.num_hints = 62;
    t.constraints.clear();
    t.forward_schedule = (0..62)
        .map(|hint_idx| BitSliceOp::Hint {
            dst: hint_idx + 2,
            hint_idx,
        })
        .collect();
    let vk = VerifierKey::from_srel(s);
    for p in PROFILES {
        let bytes =
            spliff_prover::try_prove_pair(&CpuEngine::scalar(), &vk, STATEMENT, &Pair, PRIVACY, p)
                .unwrap();
        let mut proof = SpliffProof::from_bytes(&bytes).unwrap();
        assert_eq!(proof.columns, 1);
        assert_eq!(proof.tables[0].active_rows, 2);
        assert!(proof.cascade_commitments.is_empty());
        let mut summary = spliff_verify::terminal::OpeningSummary::default();
        assert!(vk.verify_pair(STATEMENT, &bytes, p, Some(&mut summary)));
        assert_eq!(summary.target.len(), p.rank());
        // The last pair holds final evaluations after the eight folding rounds.
        let rounds = (2 * PM60_D + 2).next_power_of_two().ilog2() as usize;
        assert_eq!(proof.sumcheck_rounds.len(), rounds + 1);
        let bank = sumcheck::bank_width(p, rounds, false);
        assert_eq!(summary.response.len(), (2 + bank + p.rank()) * PM60_D);
        proof.tables[0].active_rows = 1;
        assert!(!vk.verify_pair(STATEMENT, &proof.to_bytes(), p, None));
    }
}
