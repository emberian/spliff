//! End-to-end tests of the Universal Standalone Zero-Replay Hiding `SPLF60` Closure (`columns = 3`).
use spliff_core::{srel::SparseRow, BitSliceOp::*, SrelBundle, TableSpec, TerminalProfile};
use spliff_prover::{folded::prove_folded_standalone, TableInputStream};
use spliff_verify::VerifierKey;
use std::time::Instant;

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
        let mut stmt = vec![0xaa; n / 8];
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
    let stmt = vec![0xaa; 129];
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
    // 1. Unlinked table exceeding direct limit (2000 rows * 5 wires = 10,000 coords)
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
    let stmt = vec![0xaa; n / 8];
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
        let stmt = vec![0xaa; n / 8];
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
