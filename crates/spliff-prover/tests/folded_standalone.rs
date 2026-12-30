//! End-to-end tests of the Universal Standalone Zero-Replay Hiding `SPLF60` Closure (`columns = 3 | 4`).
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
