//! Standalone SPLF60 proofs for PM60 and B4.
use spliff_core::{srel::SparseRow, BitSliceOp::*, SrelBundle, TableSpec, TerminalProfile};
use spliff_prover::{folded::prove_folded_standalone, TableInputStream};
use spliff_verify::VerifierKey;
use std::time::Instant;

fn statement_for(s: &SrelBundle, n: usize, byte: u8) -> Vec<u8> {
    assert_eq!(n % 8, 0);
    let mut statement = vec![byte; n / 8];
    statement.extend_from_slice(b"SPLIFF-APP\x01");
    statement.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
    statement.extend_from_slice(s.name.as_bytes());
    statement.extend_from_slice(&0u64.to_le_bytes());
    statement.extend_from_slice(&(n as u64).to_le_bytes());
    statement
}

struct AndStream(u64);
impl TableInputStream for AndStream {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, start: u64, count: usize, pub_out: &mut [u32], h: &mut [u32]) {
        for i in 0..count {
            let row = start + i as u64;
            pub_out[i] = (row & 1) as u32;
            h[i / 32] |= (((row >> 1) & 1) as u32) << (i % 32);
        }
    }
}

#[test]
fn rv64im_linked_b4_ragged_panels() {
    use spliff_core::{PrivacyMode, SpliffProof};
    use spliff_prover::prove_b4_standalone_with_engine;
    let w = spliff_apps::rv64im::execute("fibonacci", 65_536).unwrap();
    let streams = w.streams();
    let rows: Vec<_> = streams.iter().map(|s| s.total_rows()).collect();
    let engine = spliff_cpu::CpuEngine::new();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let profile = TerminalProfile::CompactZk;
    let proof = prove_b4_standalone_with_engine(
        &engine,
        &vk,
        &w.statement,
        &streams,
        PrivacyMode::ZkStructuralZeroSkip,
        profile,
    )
    .unwrap();
    let mut parsed = SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(parsed.columns, 5);
    assert!(parsed.tables[0].num_panels > 1);
    assert_eq!(parsed.tables[1].num_panels, 1);
    assert_eq!(vk.verify_and_counts(&w.statement, &proof), Some(rows));
    assert!(!vk.verify_single_table(&w.statement, &proof));
    assert!(!vk.verify_hiding(&w.statement, &proof, TerminalProfile::ZeroAbortZk));
    for i in 0..25 {
        let mut changed = proof.clone();
        changed[(2 * i + 1) * proof.len() / 50] ^= 1 << (i % 8);
        assert!(!vk.verify(&w.statement, &changed));
    }
    parsed.tables[1].num_panels += 1;
    assert!(!vk.verify(&w.statement, &parsed.to_bytes()));
    parsed.tables[1].num_panels -= 1;
    parsed.tables.swap(0, 1);
    assert!(!vk.verify(&w.statement, &parsed.to_bytes()));
    let mut statement = w.statement.clone();
    statement[0] ^= 1;
    assert!(!vk.verify(&statement, &proof));
}

#[test]
fn bilinear_direct_and_folded() {
    use spliff_core::PrivacyMode;
    use spliff_cpu::CpuEngine;
    use spliff_prover::try_prove_relation;
    let t = TableSpec {
        name: "affine factors".into(),
        num_wires: 5,
        public_ties: 1,
        num_hints: 1,
        onehot_chunks: vec![],
        constraints: vec![
            // b - ab = (a XOR b)*b. The -128 term also exercises the
            // wide positive coefficient in the CPU parity descriptor.
            SparseRow::bilinear_product(
                vec![(3, 1), (4, -1), (2, -128), (2, 127), (2, 1)],
                vec![(2, 1), (3, 1), (4, -2)],
                vec![(3, 1), (0, -1)],
            ),
        ],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            And { dst: 4, a: 2, b: 3 },
        ],
    };
    // Compare the signed CPU descriptors on a folded (nonbinary)
    // column. Truncating -2 * -128 would change the last coordinate.
    let cone = spliff_cpu::cone::Cone::new(&t).unwrap();
    assert_eq!(cone.rows.len(), 9);
    let w = [0i64, 7, -3, 2, 1];
    let mut actual = vec![];
    for &[offset, len] in &cone.rows[5..] {
        let start = (offset ^ spliff_cpu::cone::AFFINE) as usize;
        let dot: i64 = cone.terms[start..start + len as usize]
            .iter()
            .map(|&term| w[(term & 0xff_ffff) as usize] * i64::from((term as i32) >> 24))
            .sum();
        actual.push(dot);
    }
    assert_eq!(actual, [-3, 2, 1, -3]);
    let s = SrelBundle {
        name: "bilinear".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let vk = VerifierKey::from_srel(SrelBundle::decode(&s.encode()).unwrap());
    let profile = TerminalProfile::ZeroAbortZk;
    let engine = CpuEngine::new();
    for n in [32, 2008] {
        let mut stmt = statement_for(&s, n, 0xaa);
        let stream = AndStream(n as u64);
        let proof = if n == 32 {
            try_prove_relation(&engine, &s, &stmt, &[&stream], PrivacyMode::ZkConstantTime)
        } else {
            prove_folded_standalone(&vk, &stmt, &[&stream], profile)
        }
        .unwrap();
        assert!(vk.verify(&stmt, &proof));
        stmt[0] ^= 1;
        assert!(!vk.verify(&stmt, &proof));
    }
}

#[test]
fn popcount_folded_standalone() {
    let mut t = TableSpec {
        name: "counts".into(),
        num_wires: 4,
        public_ties: 1,
        num_hints: 1,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: vec![Hint {
            dst: 3,
            hint_idx: 0,
        }],
    };
    let mut builder = spliff_apps::Builder::new(&mut t);
    let low = builder.popcount(&[2, 3].into_iter().cycle().take(15).collect::<Vec<_>>());
    builder.popcount(&low.chain([2, 3]).cycle().take(31).collect::<Vec<_>>());
    assert_eq!(t.num_wires, 13);
    assert_eq!(t.constraints.len(), 2);
    assert!(t.constraints.iter().all(SparseRow::is_linear));
    let s = SrelBundle {
        name: "counts".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let vk = VerifierKey::from_srel(SrelBundle::decode(&s.encode()).unwrap());
    let stmt = statement_for(&s, 1032, 0xaa);
    let mut proof = prove_folded_standalone(
        &vk,
        &stmt,
        &[&AndStream(1032)],
        TerminalProfile::ZeroAbortZk,
    )
    .unwrap();
    assert!(vk.verify(&stmt, &proof));
    *proof.last_mut().unwrap() ^= 1;
    assert!(!vk.verify(&stmt, &proof));
}

#[test]
fn gram_and_v8_layout_boundaries() {
    use spliff_verify::{folded::FoldedLayout, links::fold::Layout};
    let mut s = SrelBundle {
        name: "wide".into(),
        tables: vec![TableSpec {
            name: "bits".into(),
            num_wires: 4,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![],
            forward_schedule: vec![],
            constraints: vec![SparseRow::weighted([(2, 1, 45), (3, -1, 45)])],
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let ok = Layout::for_folded(&s, vec![64], &[], false).unwrap();
    assert!(FoldedLayout::new(&s, &ok).is_some());
    // Each sign separately fits at K=128, but their sum exceeds the V8 bound.
    assert!(Layout::for_folded(&s, vec![128], &[], false).is_none());
    assert!(spliff_verify::b4_folded::layout(&s, 128, &[]).is_none());
    s.tables[0].constraints.clear();
    let wider = Layout::for_folded(&s, vec![128], &[], false).unwrap();
    s.tables[0]
        .constraints
        .push(SparseRow::weighted([(2, 1, 45), (3, -1, 45)]));
    assert!(FoldedLayout::new(&s, &wider).is_none());
    s.tables[0].constraints.clear();
    if usize::BITS >= 64 {
        // A large cone can share a small physical column. This keeps the
        // independent PCS layer-size limit well below its maximum.
        s.tables[0].constraints = vec![SparseRow::product(vec![(2, 1)], 3, 3); 32766];
        let l = Layout::for_folded(&s, vec![65537 * 128], &[], false).unwrap();
        assert_eq!(l.gram_rows(&s), Some(65537u64 * 65536));
        assert_eq!(l.gram_entry_bytes(&s), Some(8));
        assert!(FoldedLayout::new(&s, &l).is_some());
    }
}

#[test]
fn folded_standalone_unlinked_and_sha256_and_rv64im() {
    // Exercise the explicit folded route on a single unlinked table.
    let t = TableSpec {
        name: "and_pub".into(),
        num_wires: 5,
        public_ties: 1,
        num_hints: 1,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            And { dst: 4, a: 2, b: 3 },
        ],
    };
    let s = SrelBundle {
        name: "and2000".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let n = 2000usize;
    let stmt = statement_for(&s, n, 0xaa);
    let vk = VerifierKey::from_srel(s);
    let t0 = Instant::now();
    let mut proof = prove_folded_standalone(
        &vk,
        &stmt,
        &[&AndStream(n as u64)],
        TerminalProfile::ZeroAbortZk,
    )
    .expect("and2000 folded prove failed");
    let prove_ms = t0.elapsed().as_secs_f64() * 1e3;
    vk.warm_folded();
    let t1 = Instant::now();
    assert!(vk.verify(&stmt, &proof), "and2000 folded verify rejected!");
    let ver_ms = t1.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "FOLDED and2000: {} bytes, prove={prove_ms:.1}ms, verify={ver_ms:.3}ms",
        proof.len()
    );
    for i in 0..25 {
        let at = (proof.len() - 1) * i / 24;
        proof[at] ^= 1 << (i % 8);
        assert!(!vk.verify(&stmt, &proof), "tamper {i} accepted at {at}");
        proof[at] ^= 1 << (i % 8);
    }
    let mut bad_stmt = stmt.clone();
    bad_stmt[0] ^= 1;
    assert!(!vk.verify(&bad_stmt, &proof));

    // 2. Real SHA-256 (128 rows * 20,562 wires = 2.63M bits!)
    let w_sha = spliff_apps::hashes::batch(spliff_apps::hashes::Hash::Sha256, 128, false).unwrap();
    let vk_sha = VerifierKey::from_srel(w_sha.srel.clone());
    let t0 = Instant::now();
    let mut p_sha = prove_folded_standalone(
        &vk_sha,
        &w_sha.statement,
        &w_sha.streams(),
        TerminalProfile::CompactZk,
    )
    .expect("sha256-128 folded prove failed");
    let prove_ms = t0.elapsed().as_secs_f64() * 1e3;
    vk_sha.warm_folded();
    let t1 = Instant::now();
    assert!(
        vk_sha.verify(&w_sha.statement, &p_sha),
        "sha256-128 folded verify rejected!"
    );
    let ver_ms = t1.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "FOLDED sha256-128: {} bytes, prove={prove_ms:.1}ms, verify={ver_ms:.3}ms",
        p_sha.len()
    );
    for i in 0..25 {
        let at = (p_sha.len() - 1) * i / 24;
        p_sha[at] ^= 1 << (i % 8);
        assert!(!vk_sha.verify(&w_sha.statement, &p_sha));
        p_sha[at] ^= 1 << (i % 8);
    }

    // 3. Real multi-table linked RV64IM (sha256 guest, 1024 retirements, Hotwire+Shout+Twist!)
    let w_rv = spliff_apps::rv64im::execute("sha256", 1024).unwrap();
    let vk_rv = VerifierKey::from_srel(w_rv.srel.clone());
    let t0 = Instant::now();
    let mut p_rv = prove_folded_standalone(
        &vk_rv,
        &w_rv.statement,
        &w_rv.streams(),
        TerminalProfile::CompactZk,
    )
    .expect("rv64im-1024 folded prove failed");
    let prove_ms = t0.elapsed().as_secs_f64() * 1e3;
    vk_rv.warm_folded();
    let t1 = Instant::now();
    assert!(
        vk_rv.verify(&w_rv.statement, &p_rv),
        "rv64im-1024 folded verify rejected!"
    );
    let ver_ms = t1.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "FOLDED rv64im-sha256-1024: {} bytes, prove={prove_ms:.1}ms, verify={ver_ms:.3}ms",
        p_rv.len()
    );
    for i in 0..25 {
        let at = (p_rv.len() - 1) * i / 24;
        p_rv[at] ^= 1 << (i % 8);
        assert!(!vk_rv.verify(&w_rv.statement, &p_rv));
        p_rv[at] ^= 1 << (i % 8);
    }
}

/// The widest and longest tables differ. An explicit J transpose
/// would require 8 GiB even though there are fewer than 100k live bits
/// per column. Check a nonempty second block and a partial packed group.
#[test]
fn ragged_standalone_above_27_bits() {
    let table = |w| TableSpec {
        name: format!("and-{w}"),
        num_wires: w,
        public_ties: 1,
        num_hints: 1,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::product(vec![(w - 1, 1)], 2, 3)],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            And {
                dst: w - 1,
                a: 2,
                b: 3,
            },
        ],
    };
    let vk = VerifierKey::from_srel(SrelBundle {
        name: "ragged".into(),
        tables: vec![table(32769), table(63)],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    });
    let n = 128 * 1024 + 1;
    let mut statement = vec![0xaa; (n + 8usize).div_ceil(8)];
    *statement.last_mut().unwrap() = 0;
    statement.extend_from_slice(b"SPLIFF-APP\x01");
    statement.extend_from_slice(&(vk.srel.name.len() as u32).to_le_bytes());
    statement.extend_from_slice(vk.srel.name.as_bytes());
    statement.extend_from_slice(&0u64.to_le_bytes());
    statement.extend_from_slice(&8u64.to_le_bytes());
    statement.extend_from_slice(&(n as u64).to_le_bytes());
    let l = spliff_verify::links::fold::Layout::new(&vk.srel, vec![8, n], &statement).unwrap();
    let fl = spliff_verify::folded::FoldedLayout::new(&vk.srel, &l).unwrap();
    assert_eq!(fl.log_j, 28);
    assert_eq!(fl.c_pack, [1, 512]);
    let proof = prove_folded_standalone(
        &vk,
        &statement,
        &[&AndStream(8), &AndStream(n as u64)],
        TerminalProfile::ZeroAbortZk,
    )
    .unwrap();
    assert!(vk.verify(&statement, &proof));
    statement[0] ^= 1;
    assert!(!vk.verify(&statement, &proof));
}

struct UniformStream {
    rows: u64,
    tamper_row: Option<u64>,
}
impl TableInputStream for UniformStream {
    fn total_rows(&self) -> u64 {
        self.rows
    }
    fn fill_batch(&self, start: u64, count: usize, pub_out: &mut [u32], h: &mut [u32]) {
        for i in 0..count {
            let row = start + i as u64;
            // Wire 2 = public input (always 1), wire 3 = private hint (1, flipped to 0 on tamper_row).
            // The AND gate remains locally valid even on the changed row.
            pub_out[i] = 1;
            let hint = if self.tamper_row == Some(row) {
                0u32
            } else {
                1u32
            };
            h[i / 32] |= hint << (i % 32);
        }
    }
}

#[test]
fn b4_rank6_scalar_and_simd() {
    use spliff_core::PrivacyMode;
    use spliff_cpu::CpuEngine;
    use spliff_prover::prove_b4_standalone_with_engine;
    use spliff_verify::b4_folded;

    let t = TableSpec {
        name: "b4_rank6".into(),
        num_wires: 5,
        public_ties: 1,
        num_hints: 1,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            And { dst: 4, a: 2, b: 3 },
        ],
    };
    let s = SrelBundle {
        name: "b4_rank6".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let vk = VerifierKey::from_srel(s.clone());
    let simd = CpuEngine::new();
    let scalar = CpuEngine::scalar();

    for n in [128usize, 256, 512] {
        let stmt = statement_for(&s, n, 0xaa);
        let (l, shape) = b4_folded::layout(&s, n, &stmt).unwrap();
        assert_eq!(l.k, n);
        assert_eq!(shape.rank(), 6);
        assert_eq!(shape.rings(), 48);
        assert_eq!(shape.image_words(), 3072);

        let p_simd = prove_b4_standalone_with_engine(
            &simd,
            &vk,
            &stmt,
            &[&AndStream(n as u64)],
            PrivacyMode::ZkConstantTime,
            TerminalProfile::ZeroAbortZk,
        )
        .expect("b4 rank-6 SIMD prove failed");
        let p_scalar = prove_b4_standalone_with_engine(
            &scalar,
            &vk,
            &stmt,
            &[&AndStream(n as u64)],
            PrivacyMode::ZkConstantTime,
            TerminalProfile::ZeroAbortZk,
        )
        .expect("b4 rank-6 scalar prove failed");
        assert!(vk.verify(&stmt, &p_simd));
        assert!(vk.verify(&stmt, &p_scalar));
        assert!(vk.verify_single_table(&stmt, &p_simd));
        let mut bad_stmt = stmt.clone();
        bad_stmt[0] ^= 1;
        assert!(!vk.verify(&bad_stmt, &p_simd));
    }
}

#[test]
fn offdiag_gram_uniform_columns_zero_overhead_and_adversarial_tamper() {
    use spliff_core::PrivacyMode;
    use spliff_cpu::CpuEngine;
    use spliff_prover::{prove_b4_standalone_with_engine, ProveError};
    use spliff_verify::{folded::FoldedLayout, links::fold::Layout};

    let t = TableSpec {
        name: "shared_secret_cols".into(),
        num_wires: 5,
        public_ties: 1,
        num_hints: 1,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            And { dst: 4, a: 2, b: 3 },
        ],
    };
    let plain = SrelBundle {
        name: "uniform_cols_test".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let uniform = plain.clone().with_uniform_columns();
    assert!(uniform.has_uniform_columns());
    assert!(!uniform.has_link_protocol());

    let n = 128usize;
    let stmt = statement_for(&uniform, n, 0xff);
    let l = Layout::new(&uniform, vec![n], &stmt).unwrap();
    let fl = FoldedLayout::new(&uniform, &l).unwrap();
    assert!(
        !fl.non_linear,
        "Off-Diagonal Gram check must use 0 Hotwire sumcheck rounds"
    );
    assert_eq!(fl.uniform_chain, n);

    let vk_plain = VerifierKey::from_srel(plain);
    let vk_uniform = VerifierKey::from_srel(uniform.clone());
    // Exercise the Wasm single-table decoder.
    let (decoded_single, digest) =
        SrelBundle::decode_single_table_for_verify(&uniform.encode()).unwrap();
    let vk_wasm = VerifierKey::from_srel_with_digest(decoded_single, digest);

    let honest = UniformStream {
        rows: n as u64,
        tamper_row: None,
    };
    let p_plain =
        prove_folded_standalone(&vk_plain, &stmt, &[&honest], TerminalProfile::ZeroAbortZk)
            .expect("plain prove failed");
    let p_uniform =
        prove_folded_standalone(&vk_uniform, &stmt, &[&honest], TerminalProfile::ZeroAbortZk)
            .expect("uniform prove failed");
    // Both randomized openings verify. Compare their fixed transcript sections below.
    assert!(vk_plain.verify(&stmt, &p_plain));
    assert!(vk_uniform.verify(&stmt, &p_uniform));
    assert!(vk_wasm.verify_single_table(&stmt, &p_uniform));
    // Verify identical sumcheck round count (0 extra rounds!).
    let parsed_plain = spliff_core::SpliffProof::from_bytes(&p_plain).unwrap();
    let parsed_uniform = spliff_core::SpliffProof::from_bytes(&p_uniform).unwrap();
    assert_eq!(
        parsed_uniform.sumcheck_rounds.len(),
        parsed_plain.sumcheck_rounds.len(),
        "Off-Diagonal Gram check must add 0 sumcheck rounds and 0 round bytes"
    );
    assert_eq!(
        parsed_uniform.cascade_commitments.len(),
        parsed_plain.cascade_commitments.len(),
        "Off-Diagonal Gram check must add 0 commitments"
    );

    // Run the same check with rank-six B4 at K = 256.
    let n256 = 256usize;
    let stmt256 = statement_for(&uniform, n256, 0xff);
    let honest256 = UniformStream {
        rows: n256 as u64,
        tamper_row: None,
    };
    let engine = CpuEngine::new();
    let p_b4 = prove_b4_standalone_with_engine(
        &engine,
        &vk_uniform,
        &stmt256,
        &[&honest256],
        PrivacyMode::ZkConstantTime,
        TerminalProfile::ZeroAbortZk,
    )
    .expect("uniform b4 rank-6 prove failed");
    assert!(vk_uniform.verify(&stmt256, &p_b4));
    assert!(vk_wasm.verify_single_table(&stmt256, &p_b4));

    // Adversarial tamper: flip 1 private hint bit in column 7 while keeping column 7
    // 100% locally valid under TableSpec (wire 2=1, wire 3=0, wire 4=0 satisfies 2*3=4!).
    let tampered = UniformStream {
        rows: n as u64,
        tamper_row: Some(7),
    };
    // The modified witness satisfies the local relation.
    let p_plain_tampered =
        prove_folded_standalone(&vk_plain, &stmt, &[&tampered], TerminalProfile::ZeroAbortZk)
            .expect("column-7 tampered witness must be locally valid under TableSpec");
    assert!(vk_plain.verify(&stmt, &p_plain_tampered));

    // The off-diagonal Gram check must reject the mismatch at column 7.
    let err = prove_folded_standalone(
        &vk_uniform,
        &stmt,
        &[&tampered],
        TerminalProfile::ZeroAbortZk,
    )
    .expect_err("column-7 1-bit tamper MUST be rejected by Off-Diagonal Gram check");
    assert!(matches!(err, ProveError::InvalidRow));

    // Rank-six B4 must reject the same mismatch.
    let tampered256 = UniformStream {
        rows: n256 as u64,
        tamper_row: Some(7),
    };
    let err_b4 = prove_b4_standalone_with_engine(
        &engine,
        &vk_uniform,
        &stmt256,
        &[&tampered256],
        PrivacyMode::ZkConstantTime,
        TerminalProfile::ZeroAbortZk,
    )
    .expect_err("column-7 1-bit tamper MUST be rejected in B4 rank-6 standalone");
    assert!(matches!(err_b4, ProveError::InvalidRow));
}
