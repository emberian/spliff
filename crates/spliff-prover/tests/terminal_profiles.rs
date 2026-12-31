//! The direct fixture packs 44 five-wire rows into four data rings.
use spliff_core::{BitSliceOp, PrivacyMode, SpliffProof, SrelBundle, TableSpec, TerminalProfile};
use spliff_cpu::CpuEngine;
use spliff_prover::{try_prove_relation_with_profile, TableInputStream};
use spliff_verify::VerifierKey;
use TerminalProfile::*;

struct Bits;
impl TableInputStream for Bits {
    fn total_rows(&self) -> u64 {
        44
    }
    fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], h: &mut [u32]) {
        let pitch = count.div_ceil(32);
        for i in 0..count {
            let row = start + i as u64;
            for j in 0..2 {
                h[j * pitch + i / 32] |= (((row >> j) & 1) as u32) << (i % 32);
            }
        }
    }
}

fn relation() -> SrelBundle {
    let t = TableSpec {
        name: "and".into(),
        num_wires: 5,
        public_ties: 0,
        num_hints: 2,
        onehot_chunks: vec![],
        constraints: vec![spliff_core::srel::SparseRow::product(vec![(4, 1)], 2, 3)],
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
    };
    SrelBundle {
        name: "terminal".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    }
}

#[test]
fn eight_ring_terminal_profiles() {
    let s = relation();
    let vk = VerifierKey::from_srel(s.clone());
    let stmt = b"44 rows";
    let cpu = CpuEngine::scalar();
    for (profile, limit) in [
        (CompactZk, 21000),
        (ZeroAbortZk, 22500),
        (StatisticalLhlZk, 33500),
        (StatisticalLhlZk72, 33500),
    ] {
        let mut bytes = try_prove_relation_with_profile(
            &cpu,
            &s,
            stmt,
            &[&Bits],
            PrivacyMode::ZkConstantTime,
            profile,
        )
        .unwrap();
        let p = SpliffProof::from_bytes(&bytes).unwrap();
        assert_eq!(p.profile, profile);
        assert_eq!(p.columns, 1);
        assert_eq!(p.to_bytes(), bytes);
        assert_eq!(p.root_commitment.len(), profile.rank());
        assert!(bytes.len() < limit);
        assert!(vk.verify_with_profile(stmt, &bytes, profile));
        assert!(!vk.verify_with_profile(
            stmt,
            &bytes,
            if profile == CompactZk {
                ZeroAbortZk
            } else {
                CompactZk
            }
        ));
        let (_, rest) =
            spliff_core::codec::unpack_lift(profile, &p.schnorr_digest, &p.rice_response).unwrap();
        let (hint, rice) = spliff_core::codec::split_hint(rest, profile.rank()).unwrap();
        let rounds = (44usize * (5 + 1) + 2).next_power_of_two().ilog2() as usize;
        assert!(spliff_core::rice_unpack(
            rice,
            64 * (4 + spliff_verify::sumcheck::bank_width(profile, rounds, false)),
            profile.rice(1),
            i64::MAX,
            u128::MAX
        )
        .is_some());
        eprintln!(
            "{profile:?} {} bytes ({} hint, {} Rice)",
            bytes.len(),
            hint.len(),
            rice.len()
        );
        if !cfg!(debug_assertions) && std::env::var_os("SPLIFF_MEASURE_VERIFY").is_some() {
            let mut times = [std::time::Duration::ZERO; 11];
            for t in &mut times {
                let start = std::time::Instant::now();
                assert!(vk.verify(stmt, &bytes));
                *t = start.elapsed();
            }
            times.sort_unstable();
            eprintln!("median full verify {:?}", times[5]);
            let sys = spliff_verify::relation::compile_mode(&s, &p.tables, stmt, true).unwrap();
            let mut tr = spliff_verify::terminal::begin(&p);
            let (linear, rhs) = spliff_verify::sumcheck::linear(&sys, &mut tr, &p).unwrap();
            for t in &mut times {
                let start = std::time::Instant::now();
                spliff_verify::terminal::verify(
                    &vk.terminal_key_slots,
                    &p,
                    tr.clone(),
                    &linear,
                    rhs,
                )
                .unwrap();
                *t = start.elapsed();
            }
            times.sort_unstable();
            eprintln!("median terminal verify {:?}", times[5]);
        }
        for i in 0..25 {
            let j = (bytes.len() - 1) * i / 24;
            bytes[j] ^= 1 << (i % 8);
            assert!(!vk.verify(stmt, &bytes), "{profile:?} bit flip {i}");
            bytes[j] ^= 1 << (i % 8);
        }
        // Change a non-constant coefficient of each masked projection.
        // The checked constant remains unchanged, so this tests nonce binding.
        for j in 0..p.linear_tie_rings.len() {
            let mut changed = p.clone();
            let tie = &mut changed.linear_tie_rings[j];
            spliff_core::transform_ring60(tie, true);
            tie[1] = spliff_core::field::add60(tie[1], 1);
            spliff_core::transform_ring60(tie, false);
            assert!(!vk.verify(stmt, &changed.to_bytes()));
        }
        let start = bytes.len() - p.rice_response.len();
        for j in [
            72,
            73,
            start - 36,
            start,
            start + 40,
            start + 40 + hint.len(),
        ] {
            bytes[j] ^= 1;
            assert!(!vk.verify(stmt, &bytes), "{profile:?} at byte {j}");
            bytes[j] ^= 1;
        }
    }
}

/// The terminal commits the entire final PCS digit vector in one column.
#[test]
fn standalone_folded_profiles() {
    use spliff_prover::folded::prove_folded_standalone;
    use spliff_verify::pcs::layers::LEAF_LOW_RINGS;
    let vk = VerifierKey::from_srel(relation());
    let mut other = relation();
    other.name.push_str("-other");
    let other = VerifierKey::from_srel(other);
    assert_ne!(vk.vk_digest, other.vk_digest);
    assert!(std::ptr::eq(vk.pcs_key(), other.pcs_key()));
    #[cfg(not(target_family = "wasm"))]
    assert!(std::ptr::eq(
        vk.pcs_key().prepared_freqs(),
        other.pcs_key().prepared_freqs()
    ));
    let stmt = b"single terminal folded opening";
    let layout = spliff_verify::links::fold::Layout::for_folded(&vk.srel, vec![44], stmt, false)
        .unwrap();
    let data = spliff_verify::folded::FoldedLayout::new(&vk.srel, &layout)
        .unwrap()
        .terminal_rings();
    for profile in [CompactZk, ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72] {
        let bytes = prove_folded_standalone(&vk, stmt, &[&Bits], profile).unwrap();
        let mut p = SpliffProof::from_bytes(&bytes).unwrap();
        assert_eq!(p.columns, 3);
        let opening = vk.verify_folded_opening(stmt, &bytes, profile).unwrap();
        let bank = spliff_verify::sumcheck::bank_width(profile, 0, false);
        let n = (data + LEAF_LOW_RINGS + bank + profile.rank()) * 64;
        assert_eq!(opening.response.len(), n);
        assert_eq!(opening.bound_sq, (2 * n as u128) << (2 * profile.rice(3)));
        assert_eq!(
            opening.norm_sq,
            opening
                .response
                .iter()
                .map(|&x| i128::from(x).pow(2) as u128)
                .sum::<u128>()
        );
        assert!(opening.norm_sq <= opening.bound_sq);
        assert!(!other.verify(stmt, &bytes));
        assert!(!vk.verify(b"changed", &bytes));
        // Tree roots have 12 rings and leaf column images 12 + 6.
        for i in (0..p.cascade_commitments.len()).step_by(6) {
            p.cascade_commitments[i][13] ^= 1;
            assert!(!vk.verify(stmt, &p.to_bytes()));
            p.cascade_commitments[i][13] ^= 1;
        }
        let mut damaged = p.clone();
        damaged.sumcheck_rounds.last_mut().unwrap().0 .0[0] ^= 1;
        assert!(!vk.verify(stmt, &damaged.to_bytes()));
        p.cascade_commitments.pop();
        assert!(!vk.verify(stmt, &p.to_bytes()));
    }
}

/// Check the actual replay path including 19 table summaries. These are
/// small CPU AND tables, not a replay of an Ethereum block.
#[test]
fn nineteen_table_folded_profiles() {
    use spliff_prover::{
        cascade::{prove_folded_with_profile, replay_binding},
        FusedTableEngine,
    };
    let mut s = relation();
    s.tables.resize(19, s.tables[0].clone());
    let cpu = CpuEngine::scalar();
    let vk = VerifierKey::from_srel(s);
    // Several tables state their row counts in the trailer.
    let mut stmt = b"SPLIFF-APP\x01".to_vec();
    stmt.extend((vk.srel.name.len() as u32).to_le_bytes());
    stmt.extend(vk.srel.name.as_bytes());
    stmt.extend(0u64.to_le_bytes());
    for _ in &vk.srel.tables {
        stmt.extend(44u64.to_le_bytes());
    }
    let stmt = &stmt[..];
    let states: Vec<_> = vk
        .srel
        .tables
        .iter()
        .enumerate()
        .map(|(i, t)| {
            cpu.prove_table_fused(
                i as u16,
                t,
                &Bits,
                &[i as u8; 32],
                PrivacyMode::ZkConstantTime,
            )
        })
        .collect();
    let binding = replay_binding(&vk, stmt, &states).unwrap();
    for (profile, limit) in [
        (CompactZk, 21000),
        (ZeroAbortZk, 22500),
        (StatisticalLhlZk, 33500),
        (StatisticalLhlZk72, 33500),
    ] {
        let b = prove_folded_with_profile(&vk, stmt, &states, profile).unwrap();
        let p = SpliffProof::from_bytes(&b).unwrap();
        assert_eq!(p.tables.len(), 19);
        assert!(p.needs_replay());
        assert!(!vk.verify(stmt, &b));
        assert!(vk.verify_folded(stmt, &b, &binding));
        eprintln!("{profile:?} 19 folded tables, {} bytes", b.len());
        assert!(b.len() < limit);
    }
}
