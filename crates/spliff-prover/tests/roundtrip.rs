use spliff_core::{
    srel::SparseRow, BitSliceOp::*, PrivacyMode::ZkConstantTime, SpliffProof, SrelBundle, TableSpec,
};
use spliff_cpu::CpuEngine;
use spliff_prover::{prove_relation, try_prove_relation, FusedTableEngine, TableInputStream};
use spliff_verify::VerifierKey;

struct Stream(u64);
impl TableInputStream for Stream {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], h: &mut [u32]) {
        let pitch = count.div_ceil(32);
        for i in 0..count {
            for j in 0..2 {
                h[j * pitch + i / 32] |= ((((start + i as u64) >> j) & 1) as u32) << (i % 32);
            }
        }
    }
}

fn bundle(n: usize) -> SrelBundle {
    let t = TableSpec {
        name: "and".into(),
        num_wires: 5,
        public_ties: 0,
        num_hints: 2,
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
    SrelBundle {
        name: "matrix".into(),
        tables: vec![t; n],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    }
}

/// Several tables, links, a ROM or a memory state their row counts in the trailer.
fn counted(s: &SrelBundle, public: &[u8], rows: &[u64]) -> Vec<u8> {
    let mut stmt = public.to_vec();
    stmt.extend(b"SPLIFF-APP\x01");
    stmt.extend((s.name.len() as u32).to_le_bytes());
    stmt.extend(s.name.as_bytes());
    stmt.extend(0u64.to_le_bytes());
    for n in rows {
        stmt.extend(n.to_le_bytes());
    }
    stmt
}

#[test]
fn folded_row_budget_precedes_panel_allocation() {
    use spliff_verify::links::fold::Layout;
    let cap = 1usize << 30;
    let s = bundle(1);
    assert!(Layout::for_folded(&s, vec![cap], &[], false).is_some());
    for rows in [cap + 1, u32::MAX as usize, usize::MAX] {
        assert!(Layout::for_folded(&s, vec![rows], &[], false).is_none());
    }
    let two = bundle(2);
    let stmt = counted(&two, &[], &[cap as u64, 1]);
    assert!(Layout::for_folded(&two, vec![cap, 1], &stmt, false).is_none());
}

#[test]
fn cpu_roundtrip() {
    let s = bundle(1);
    let stream = Stream(7);
    let stmt = b"seven";
    let b = prove_relation(&CpuEngine::new(), &s, stmt, &[&stream], ZkConstantTime);
    if b.is_empty() {
        panic!(
            "{:?}",
            try_prove_relation(&CpuEngine::scalar(), &s, stmt, &[&stream], ZkConstantTime).err()
        );
    }
    assert!(b.len() < 42000);
    let proof = SpliffProof::from_bytes(&b).unwrap();
    assert_eq!(proof.to_bytes(), b);
    let mut reserved = b.clone();
    let mode = spliff_core::wire::PROOF_MAGIC.len() + 2 * 32 + 1;
    reserved[mode] = 1;
    reserved.splice(
        mode + 1..mode + 1,
        [0u32.to_le_bytes(), 1u32.to_le_bytes()]
            .concat()
            .into_iter()
            .chain([0; 64]),
    );
    assert!(SpliffProof::from_bytes(&reserved).is_none());
    if let Some(path) = std::env::var_os("SPLIFF_DIRECT_FIXTURE") {
        let dir = std::path::Path::new(&path);
        std::fs::write(dir.join("spliff-direct-srel"), s.encode()).unwrap();
        std::fs::write(dir.join("spliff-direct-stmt"), stmt).unwrap();
        std::fs::write(dir.join("spliff-direct-proof"), &b).unwrap();
    }
    let vk = VerifierKey::from_srel(s);
    assert!(vk.verify(stmt, &b));
    if std::env::var_os("SPLIFF_MEASURE_VERIFY").is_some() {
        let mut samples = Vec::new();
        for _ in 0..if cfg!(debug_assertions) { 2 } else { 101 } {
            let now = std::time::Instant::now();
            assert!(vk.verify(stmt, &b));
            samples.push(now.elapsed());
        }
        samples.sort();
        eprintln!(
            "{} bytes, median verify {:?}",
            b.len(),
            samples[samples.len() / 2]
        );
    }
    assert!(!vk.verify(b"eight", &b));
    assert!(!vk.verify(stmt, &b[..72]));
    assert!(!vk.verify(stmt, &b[..b.len() - 1]));
    let mut changed = b.clone();
    changed.push(0);
    assert!(!vk.verify(stmt, &changed));
    changed.pop();
    for i in [
        0,
        7,
        8,
        39,
        40,
        71,
        72,
        73,
        75,
        77,
        85,
        90,
        91,
        122,
        123,
        512,
        10001,
        10365,
        10400,
        11568,
        12000,
        12232,
        b.len() / 2,
        b.len() - 1,
    ] {
        changed[i] ^= 1;
        assert!(!vk.verify(stmt, &changed), "bit {i}");
        changed[i] ^= 1;
    }
}
#[test]
fn uneven_tables_and_invalid_matrix() {
    let mut s = bundle(2);
    let streams: [&dyn TableInputStream; 2] = [&Stream(65), &Stream(1)];
    let stmt = &counted(&s, &[], &[65, 1])[..];
    let b = try_prove_relation(&CpuEngine::new(), &s, stmt, &streams, ZkConstantTime).unwrap();
    assert!(b.len() < 52000);
    assert!(VerifierKey::from_srel(s.clone()).verify(stmt, &b));
    s.tables[0].constraints[0] = SparseRow::product(vec![(4, -1)], 2, 3);
    assert!(!VerifierKey::from_srel(s.clone()).verify(stmt, &b));
    assert!(try_prove_relation(&CpuEngine::new(), &s, stmt, &streams, ZkConstantTime).is_err());
}

#[test]
fn b4_key_and_quotient() {
    use spliff_core::{
        b4::BlockKey,
        field::{B4_P1, B4_P2},
    };
    use spliff_prover::bridge::Bridge;
    let s = bundle(1);
    let mut st = CpuEngine::new().prove_table_fused(
        0,
        &s.tables[0],
        &Stream(129),
        &[29; 32],
        ZkConstantTime,
    );
    let k = BlockKey::new(2);
    assert_eq!(spliff_core::b4::key(2), spliff_cpu::panel::key(2));
    let bridge = Bridge::checked(&k, &st).unwrap();
    assert_eq!(bridge.quotient.len(), spliff_core::b4::IMAGE);
    for (block, q) in bridge.quotient.chunks_exact(256).enumerate() {
        let prime = block % 2;
        let polys: Vec<_> = (0..k.rings())
            .map(|i| k.poly(i, block / 2, prime))
            .collect();
        for j in [0, 1, 71, 127, 255] {
            let mut expected = 0i128;
            for (i, &v) in st.folded_z.iter().enumerate() {
                let a = &polys[i / 256];
                let term = i128::from(a[(j + 256 - i % 256) % 256]) * i128::from(v);
                expected += if j >= i % 256 { term } else { -term };
            }
            assert_eq!(
                expected,
                i128::from(bridge.image[block * 256 + j])
                    + i128::from([B4_P1, B4_P2][prime]) * i128::from(q[j])
            );
        }
    }
    for prime in 0..2 {
        let mut bad = st.clone();
        let a = &mut bad.folded_b4_cm[spliff_core::B4_RANK - 1];
        if prime == 0 {
            a.p1[12] = (a.p1[12] + 1) % B4_P1;
        } else {
            a.p2[12] = (a.p2[12] + 1) % B4_P2;
        }
        assert!(Bridge::checked(&k, &bad).is_err());
    }
    st.folded_z[51] += 1;
    assert!(Bridge::checked(&k, &st).is_err());
}

#[test]
fn one_column_terminal_over_4096_coordinates() {
    let s = bundle(1);
    let stmt = b"one column";
    let b = try_prove_relation(
        &CpuEngine::scalar(),
        &s,
        stmt,
        &[&Stream(820)],
        ZkConstantTime,
    )
    .unwrap();
    assert_eq!(SpliffProof::from_bytes(&b).unwrap().columns, 1);
    assert!(VerifierKey::from_srel(s).verify(stmt, &b));
}

#[test]
fn full_width_split_opening_needs_independent_replay() {
    let mut s = bundle(1);
    s.tables[0].num_wires = 65536;
    let stream = Stream(2);
    let stmt = b"full-width";
    // Request the replay format explicitly. The general prover now
    // produces a standalone opening for this shape.
    let vk = VerifierKey::from_srel(s);
    let mut seed = blake3::Hasher::new_keyed(&vk.vk_digest);
    seed.update(blake3::hash(stmt).as_bytes())
        .update(&0u32.to_le_bytes());
    let state = CpuEngine::new().prove_table_fused(
        0,
        &vk.srel.tables[0],
        &stream,
        seed.finalize().as_bytes(),
        ZkConstantTime,
    );
    let b = spliff_prover::cascade::prove_folded(&vk, stmt, &[state]).unwrap();
    assert!(b.len() < 42000);
    let mut p = SpliffProof::from_bytes(&b).unwrap();
    assert_eq!(p.cascade_commitments.len(), 1);
    assert!(!vk.verify(stmt, &b));
    let binding =
        spliff_prover::replay_relation(&CpuEngine::scalar(), &vk, stmt, &[&stream], ZkConstantTime)
            .unwrap();
    let reference = binding.to_bytes();
    let mut binding = spliff_verify::cascade::FoldBinding::from_bytes(&reference).unwrap();
    if let Some(path) = std::env::var_os("SPLIFF_DIRECT_FIXTURE") {
        let dir = std::path::Path::new(&path);
        std::fs::write(dir.join("spliff-folded-reference"), reference).unwrap();
        std::fs::write(dir.join("spliff-folded-stmt"), stmt).unwrap();
        std::fs::write(dir.join("spliff-folded-proof"), &b).unwrap();
    }
    assert!(vk.verify_folded(stmt, &b, &binding));
    binding.image[0][0] ^= 1;
    assert!(!vk.verify_folded(stmt, &b, &binding));
    binding.image[0][0] ^= 1;
    let vk = vk.with_fold_binding(binding);
    assert!(vk.verify(stmt, &b));
    p.cascade_commitments[0][0] ^= 1;
    assert!(!vk.verify(stmt, &p.to_bytes()));
}

struct Pointers([u8; 3]);
impl TableInputStream for Pointers {
    fn total_rows(&self) -> u64 {
        3
    }
    fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], h: &mut [u32]) {
        for r in 0..count {
            let i = start as usize + r;
            h[self.0[i] as usize] |= 1 << r;
            h[4 + i % 2] |= 1 << r;
            h[6] |= 1 << r;
        }
    }
}

#[test]
fn linked_three_cycles() {
    use spliff_core::{
        HotwireLinkSpec, OneHotChunkSpec, ShoutRomSpec, TwistMemSpec, VirtualOperandSpec,
    };
    let time = OneHotChunkSpec {
        base_wire: 2,
        log_width: 2,
    };
    let addr = OneHotChunkSpec {
        base_wire: 6,
        log_width: 1,
    };
    let mut s = bundle(1);
    s.tables[0] = TableSpec {
        name: "ports".into(),
        num_wires: 9,
        num_hints: 7,
        public_ties: 0,
        constraints: vec![],
        onehot_chunks: vec![time, addr],
        forward_schedule: (0..7)
            .map(|i| Hint {
                dst: i + 2,
                hint_idx: i,
            })
            .collect(),
    };
    s.shout_roms.push(ShoutRomSpec {
        name: "values".into(),
        reader_table: 0,
        addr_chunks: vec![addr],
        log_entries: 1,
        value_cols: vec![],
        virtual_out_id: 0,
    });
    s.twist_memories.push(TwistMemSpec {
        name: "words".into(),
        accessor_table: 0,
        log_cells: 1,
        block_words: 4,
        addr_chunks: vec![addr],
        delta_wires: vec![(8, 1)],
    });
    s.hotwire = Some(HotwireLinkSpec {
        regions: vec![(0, vec![time], vec![1], vec![1])],
        // Read-before-write values are [0,0,1]. Following cycle
        // pointers [2,0,1] selects [1,0,0].
        bindings: vec![
            spliff_core::srel::WireLink::Memory(0, 3, 1),
            spliff_core::srel::WireLink::Virtual {
                read_index: 0,
                dst: spliff_core::srel::Port(0, 0, 4),
                bits: 1,
            },
        ],
        virtual_reads: vec![VirtualOperandSpec {
            source_table: 0,
            target_space: 0,
            word_offset: 0,
        }],
    });
    let cpu = CpuEngine::new();
    let stmt = &counted(&s, &[], &[3])[..];
    let b = try_prove_relation(&cpu, &s, stmt, &[&Pointers([2, 0, 1])], ZkConstantTime).unwrap();
    assert!(VerifierKey::from_srel(s.clone()).verify(stmt, &b));
    for ids in [[0, 0, 1], [0, 1, 3]] {
        assert!(try_prove_relation(&cpu, &s, stmt, &[&Pointers(ids)], ZkConstantTime).is_err());
    }
}

#[test]
fn fixed_stride_roundtrip() {
    use spliff_core::{HotwireLinkSpec, TerminalProfile, srel::{Port, WireLink::*}};
    use spliff_verify::links::fold::Layout;
    let mut s = bundle(2);
    // Both low bits alternate 0,1,0. The pinned high bit is one
    // at rows 2,6,10. Repetitions stop before the fourth cube entry.
    s.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![
            CopyStride(Port(0, 0, 2), Port(1, 0, 2), 1, 3, 1, 3),
            PinStride(Port(1, 2, 3), 1, 1, 3, 4),
        ],
    });
    let vk = VerifierKey::from_srel(SrelBundle::decode(&s.encode()).unwrap());
    let streams: [&dyn TableInputStream; 2] = [&Stream(3), &Stream(11)];
    let stmt = &counted(&s, &[], &[3, 11])[..];
    let proof = try_prove_relation(&CpuEngine::new(), &s, stmt, &streams, ZkConstantTime).unwrap();
    assert!(vk.verify(stmt, &proof));
    let folded = spliff_prover::folded::prove_folded_standalone(
        &vk, stmt, &streams, TerminalProfile::CompactZk,
    ).unwrap();
    assert!(vk.verify(stmt, &folded));

    for link in [
        PinStride(Port(1, 2, 3), 1, 1, 0, 4),
        PinStride(Port(1, 2, 3), 1, 1, 1, 4),
        PinStride(Port(1, 2, 3), 1, 1, 3, 0),
        PinStride(Port(1, 2, 3), 1, 1, 3, u32::MAX),
        CopyStride(Port(0, 0, 2), Port(1, 0, 2), 1, 3, 1, 6),
    ] {
        s.hotwire.as_mut().unwrap().bindings[0] = link;
        assert!(Layout::new(&s, vec![3, 11], stmt).is_none());
    }
    // The first row agrees, the following repetitions do not.
    s.hotwire.as_mut().unwrap().bindings[0] =
        CopyStride(Port(0, 0, 2), Port(1, 0, 2), 1, 3, 1, 2);
    let bad = VerifierKey::from_srel(s.clone());
    assert!(!bad.verify(stmt, &proof));
    assert!(!bad.verify(stmt, &folded));
    if let Ok(bytes) = try_prove_relation(&CpuEngine::new(), &s, stmt, &streams, ZkConstantTime) {
        assert!(!bad.verify(stmt, &bytes));
    }
}
