//! Check only public-key verification here. No replay binding or shared prover state.
use spliff_core::{srel::SparseRow, BitSliceOp, PrivacyMode, SpliffProof, SrelBundle, TableSpec};
use spliff_cpu::CpuEngine;
use spliff_prover::{try_prove_relation, TableInputStream};
use spliff_verify::VerifierKey;

struct Rows(u64);
impl TableInputStream for Rows {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        let pitch = n.div_ceil(32);
        for i in 0..n {
            let row = start as usize + i;
            public[i] = (row & 1) as u32;
            hints[i / 32] |= ((row >> 1 & 1) as u32) << (i % 32);
            hints[pitch + i / 32] |= ((row >> 2 & 1) as u32) << (i % 32);
        }
    }
}

fn check(s: &SrelBundle, stmt: &[u8], streams: &[&dyn TableInputStream]) -> SpliffProof {
    let proof = try_prove_relation(
        &CpuEngine::new(),
        s,
        stmt,
        streams,
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    let p = SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(p.to_bytes(), proof);
    let vk = VerifierKey::from_srel(SrelBundle::decode(&s.encode()).unwrap());
    let now = std::time::Instant::now();
    let ok = vk.verify(stmt, &proof);
    eprintln!(
        "{} {:?} wires, {} bytes, {} columns, {:?} verify, accepted={ok}",
        s.name,
        s.tables.iter().map(|t| t.num_wires).collect::<Vec<_>>(),
        proof.len(),
        p.columns,
        now.elapsed()
    );
    assert!(ok);
    assert!(!p.needs_replay());
    if std::env::var_os("SPLIFF_MEASURE_VERIFY").is_some() {
        let mut times = [std::time::Duration::ZERO; 31];
        for t in &mut times {
            let start = std::time::Instant::now();
            assert!(vk.verify(stmt, &proof));
            *t = start.elapsed();
        }
        times.sort_unstable();
        eprintln!("{} prepared native median {:?}", s.name, times[15]);
    }
    assert!(proof.len() < if s.tables.len() == 1 { 42000 } else { 52000 });
    let mut changed = proof.clone();
    for i in 0..25 {
        let at = (proof.len() - 1) * i / 24;
        changed[at] ^= 1 << (i % 8);
        assert!(!vk.verify(stmt, &changed), "mutation {i} at {at}");
        changed[at] ^= 1 << (i % 8);
    }
    let mut other = stmt.to_vec();
    other[0] ^= 1;
    assert!(!vk.verify(&other, &proof));
    if let Some(dir) = std::env::var_os("SPLIFF_STANDALONE_FIXTURE") {
        let dir = std::path::Path::new(&dir).join(&s.name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("relation.srel"), s.encode()).unwrap();
        std::fs::write(dir.join("statement.bin"), stmt).unwrap();
        std::fs::write(dir.join("proof.bin"), proof).unwrap();
    }
    p
}

#[test]
fn single_column_binds_matrix_public_bits_and_all_root_rows() {
    let t = TableSpec {
        name: "adder".into(),
        num_wires: 7,
        public_ties: 1,
        num_hints: 2,
        onehot_chunks: vec![],
        forward_schedule: vec![
            BitSliceOp::Hint {
                dst: 3,
                hint_idx: 0,
            },
            BitSliceOp::Hint {
                dst: 4,
                hint_idx: 1,
            },
            BitSliceOp::SkipAdd {
                dst_lo: 5,
                dst_hi: 6,
                inputs: [2, 2, 3, 3, 4, 4, 0],
            },
        ],
        constraints: vec![
            SparseRow::affine_bit(vec![(2, 1), (3, 1), (4, 1), (6, -2)]),
            SparseRow::weighted([(2, 1, 31), (3, 1, 31), (4, 1, 31), (5, -1, 31), (6, -1, 32)]),
        ],
    };
    for count in [1, 2, 19] {
        let s = SrelBundle {
            name: format!("adder-{count}"),
            tables: vec![t.clone(); count],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        };
        let n = match count {
            19 => 40,
            2 => 384,
            _ => 640,
        };
        let rows = Rows(n);
        let streams: Vec<&dyn TableInputStream> = vec![&rows; count];
        let mut stmt = vec![0xaa; (n as usize / 8) * count];
        if count > 1 {
            stmt.extend_from_slice(b"SPLIFF-APP\x01");
            stmt.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
            stmt.extend_from_slice(s.name.as_bytes());
            stmt.extend_from_slice(&0u64.to_le_bytes());
            for _ in 0..count {
                stmt.extend_from_slice(&n.to_le_bytes());
            }
        }
        let mut p = check(&s, &stmt, &streams);
        assert_eq!(p.columns, 1);
        let vk = VerifierKey::from_srel(s.clone());
        for i in [0, p.profile.rank() - 1] {
            p.root_commitment[i][17] ^= 1;
            assert!(!vk.verify(&stmt, &p.to_bytes()));
            p.root_commitment[i][17] ^= 1;
        }
        p.cascade_commitments.push([0; 64]);
        assert!(!vk.verify(&stmt, &p.to_bytes()));
        let mut wrong = stmt;
        wrong[7] ^= 16;
        assert!(try_prove_relation(
            &CpuEngine::new(),
            &s,
            &wrong,
            &streams,
            PrivacyMode::ZkConstantTime
        )
        .is_err());
    }
}

#[test]
fn rv64im_public_key() {
    let w = spliff_apps::rv64im::execute("fibonacci", 32).unwrap();
    let mut proof = check(&w.srel, &w.statement, &w.streams());
    let vk = VerifierKey::from_srel(w.srel);
    // Alter only the link prefix, keeping the matrix and leaf bytes.
    let (first, _) = &mut proof.sumcheck_rounds[0];
    first.0[0] ^= 1;
    assert!(!vk.verify(&w.statement, &proof.to_bytes()));
}
