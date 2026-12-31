//! Transcript freshness and candidate-witness regressions for each receipt family.
use spliff_core::{
    srel::{SparseRow, WireLink},
    BitSliceOp::*,
    HotwireLinkSpec, OneHotChunkSpec, PrivacyMode, ShoutRomSpec, SpliffProof, SrelBundle,
    TableSpec, TerminalProfile, E4,
};
use spliff_cpu::CpuEngine;
use spliff_prover::{
    folded::prove_folded_standalone, prove_b4_standalone_with_engine, try_prove_hiding,
    TableInputStream,
};
use spliff_verify::{pcs::E4Cursor, VerifierKey};

/// Wire 2 is the public bit `row & 1`, wire 3 a private bit of `secret`, wire 4 their AND.
struct Witness {
    rows: u64,
    secret: u64,
}

impl TableInputStream for Witness {
    fn total_rows(&self) -> u64 {
        self.rows
    }
    fn fill_batch(&self, start: u64, count: usize, pub_out: &mut [u32], h: &mut [u32]) {
        for i in 0..count {
            let row = start + i as u64;
            pub_out[i] = (row & 1) as u32;
            h[i / 32] |= ((self.secret >> (row % 64) & 1) as u32) << (i % 32);
        }
    }
}

fn and_relation() -> SrelBundle {
    SrelBundle {
        name: "and_pub".into(),
        tables: vec![TableSpec {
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
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    }
}

const SECRET: u64 = 0x9e37_79b9_7f4a_7c15;

/// The public bits, then the trailer that states the row count of each table.
fn counted(s: &SrelBundle, public: &[u8], payload: &[u8], rows: &[u64]) -> Vec<u8> {
    let mut stmt = public.to_vec();
    stmt.extend(b"SPLIFF-APP\x01");
    stmt.extend((s.name.len() as u32).to_le_bytes());
    stmt.extend(s.name.as_bytes());
    stmt.extend((payload.len() as u64).to_le_bytes());
    stmt.extend(payload);
    for n in rows {
        stmt.extend(n.to_le_bytes());
    }
    stmt
}

#[test]
fn direct_receipt_is_masked_and_fresh_for_the_same_witness() {
    let s = and_relation();
    let vk = VerifierKey::from_srel(s.clone());
    let engine = CpuEngine::new();
    let profile = TerminalProfile::default();
    let n = 32u64;
    let stmt = counted(&s, &vec![0xaa; n as usize / 8], &[], &[n]);
    let prove = || {
        try_prove_hiding(
            &engine,
            &s,
            &stmt,
            &[&Witness {
                rows: n,
                secret: SECRET,
            }],
            PrivacyMode::ZkConstantTime,
            profile,
        )
        .expect("a small unlinked relation has a masked format")
    };
    let (first, second) = (prove(), prove());
    for receipt in [&first, &second] {
        assert!(vk.masks_transcript(receipt));
        assert!(vk.verify_hiding(&stmt, receipt, profile));
    }
    assert_ne!(profile, TerminalProfile::CompactZk);
    assert!(!vk.verify_hiding(&stmt, &first, TerminalProfile::CompactZk));

    let a = SpliffProof::from_bytes(&first).unwrap();
    let b = SpliffProof::from_bytes(&second).unwrap();
    assert_eq!(a.columns, 1);
    assert_ne!(a.root_commitment, b.root_commitment);
    assert_ne!(a.linear_tie_rings, b.linear_tie_rings);
    // Every round message and both final evaluations carry their own pad.
    assert_eq!(a.sumcheck_rounds.len(), b.sumcheck_rounds.len());
    assert!(!a.sumcheck_rounds.is_empty());
    for (i, (x, y)) in a.sumcheck_rounds.iter().zip(&b.sumcheck_rounds).enumerate() {
        assert!(x.0 .0 != y.0 .0 && x.1 .0 != y.1 .0, "round {i} repeated");
    }
}

// A fresh proof of either candidate, including the correct one, must
// miss every root and field message. This regression checks freshness.
fn folded_candidates(columns: u8, profile: TerminalProfile) {
    let vk = VerifierKey::from_srel(and_relation());
    let engine = CpuEngine::new();
    let stmt = counted(&vk.srel, &[0b10], &[], &[2]);
    let prove = |secret| {
        let w = Witness { rows: 2, secret };
        let receipt = if columns == 3 {
            prove_folded_standalone(&vk, &stmt, &[&w], profile)
        } else {
            prove_b4_standalone_with_engine(
                &engine,
                &vk,
                &stmt,
                &[&w],
                PrivacyMode::ZkConstantTime,
                profile,
            )
        }
        .unwrap();
        assert!(vk.verify_hiding(&stmt, &receipt, profile));
        let p = SpliffProof::from_bytes(&receipt).unwrap();
        assert_eq!(p.columns, columns);
        p
    };
    let target = prove(SECRET);
    assert!(!target.cascade_commitments.is_empty());
    let mut bytes = target.to_bytes();
    for i in 0..25 {
        let j = (bytes.len() - 1) * i / 24;
        bytes[j] ^= 1 << (i % 8);
        assert!(!vk.verify_hiding(&stmt, &bytes, profile), "mutation {i}");
        bytes[j] ^= 1 << (i % 8);
    }
    eprintln!("columns={columns} bytes={} rejected=25/25", bytes.len());
    let messages = |p: &SpliffProof| {
        let mut cursor = E4Cursor::new(&p.sumcheck_rounds);
        let mut v: Vec<_> = (0..p.sumcheck_rounds.len() * 4)
            .map(|_| cursor.next_e4().unwrap())
            .collect();
        while v.last() == Some(&E4::ZERO) {
            v.pop();
        }
        v
    };
    let m = messages(&target);
    assert!(!m.is_empty());
    for candidate in [SECRET ^ 2, SECRET] {
        let p = prove(candidate);
        assert_ne!(p.root_commitment, target.root_commitment);
        assert_eq!(
            p.cascade_commitments.len(),
            target.cascade_commitments.len()
        );
        for (i, (x, y)) in p
            .cascade_commitments
            .iter()
            .zip(&target.cascade_commitments)
            .enumerate()
        {
            assert_ne!(x, y, "root ring {i}");
        }
        let v = messages(&p);
        assert_eq!(m.len(), v.len());
        for (i, (x, y)) in v.iter().zip(&m).enumerate() {
            assert_ne!(x, y, "field message {i}");
        }
    }
    let mut bad = target;
    let last = &mut bad.sumcheck_rounds.last_mut().unwrap().0 .0[0];
    *last = spliff_core::field::add60(*last, 1);
    assert!(!vk.verify_hiding(&stmt, &bad.to_bytes(), profile));
}

#[test]
fn folded_pm60_candidates() {
    folded_candidates(3, TerminalProfile::ZeroAbortZk);
}

#[test]
fn folded_b4_candidates() {
    folded_candidates(5, TerminalProfile::StatisticalLhlZk);
}

#[test]
fn hiding_routes_uniform_columns_to_a_single_terminal_column() {
    let s = and_relation().with_uniform_columns();
    let vk = VerifierKey::from_srel(s.clone());
    let engine = CpuEngine::new();
    for profile in [
        TerminalProfile::CompactZk,
        TerminalProfile::StatisticalLhlZk72,
    ] {
        let w = Witness {
            rows: 1,
            secret: SECRET,
        };
        let receipt = try_prove_hiding(
            &engine,
            &s,
            &[0],
            &[&w],
            PrivacyMode::ZkStructuralZeroSkip,
            profile,
        )
        .unwrap();
        assert!(vk.verify_hiding(&[0], &receipt, profile));
        let mut p = SpliffProof::from_bytes(&receipt).unwrap();
        assert_eq!(p.columns, 3);
        p.cascade_commitments.last_mut().unwrap()[0] ^= 1;
        assert!(!vk.verify_hiding(&[0], &p.to_bytes(), profile));
    }
}

#[test]
fn folded_link_pads() {
    let vk = VerifierKey::from_srel(lookup_relation());
    let profile = TerminalProfile::ZeroAbortZk;
    let stmt = counted(&vk.srel, &[], &[], &[1]);
    let prove = || {
        let bytes = prove_folded_standalone(&vk, &stmt, &[&Lookup(6)], profile).unwrap();
        assert!(vk.verify_hiding(&stmt, &bytes, profile));
        let p = SpliffProof::from_bytes(&bytes).unwrap();
        assert_eq!(p.columns, 3);
        p
    };
    let mut a = prove();
    let b = prove();
    assert_ne!(a.sumcheck_rounds[0], b.sumcheck_rounds[0]);
    a.sumcheck_rounds[0] = b.sumcheck_rounds[0];
    assert!(!vk.verify_hiding(&stmt, &a.to_bytes(), profile));
}

/// One row reads a 16-entry ROM at a private two-digit address and
/// holds the two bits it read.
struct Lookup(usize);

fn rom_entry(addr: usize) -> usize {
    (addr * 7 + 3) % 4
}

impl TableInputStream for Lookup {
    fn total_rows(&self) -> u64 {
        1
    }
    fn fill_batch(&self, _: u64, count: usize, _: &mut [u32], h: &mut [u32]) {
        assert_eq!(count, 1);
        let mut set = |hint: usize| h[hint] |= 1;
        set(self.0 & 3);
        set(4 + (self.0 >> 2));
        for bit in 0..2 {
            if rom_entry(self.0) >> bit & 1 != 0 {
                set(8 + bit);
            }
        }
    }
}

fn lookup_relation() -> SrelBundle {
    let digit = |base_wire| OneHotChunkSpec {
        base_wire,
        log_width: 2,
    };
    SrelBundle {
        name: "lookup".into(),
        tables: vec![TableSpec {
            name: "lookup".into(),
            num_wires: 12,
            public_ties: 0,
            num_hints: 10,
            onehot_chunks: vec![],
            constraints: vec![],
            forward_schedule: (0..10)
                .map(|i| Hint {
                    dst: i + 2,
                    hint_idx: i,
                })
                .collect(),
        }],
        shout_roms: vec![ShoutRomSpec {
            name: "entries".into(),
            reader_table: 0,
            log_entries: 4,
            virtual_out_id: 1,
            value_cols: vec![(0..16).map(|i| rom_entry(i) as i64).collect()],
            addr_chunks: vec![digit(2), digit(6)],
        }],
        twist_memories: vec![],
        hotwire: Some(HotwireLinkSpec {
            regions: vec![],
            bindings: vec![WireLink::Rom(0, 0, 10, 2)],
            virtual_reads: vec![],
        }),
    }
}

/// The E4 messages of the link transcript, which precede the matrix rounds.
fn link_messages(vk: &VerifierKey, statement: &[u8], receipt: &[u8]) -> Vec<E4> {
    let p = SpliffProof::from_bytes(receipt).unwrap();
    assert_eq!(p.columns, 1);
    let (sys, layout) =
        spliff_verify::relation::compile_packed(&vk.srel, &p.tables, statement).unwrap();
    assert!(layout.is_some());
    let rows = sys.equations.len() + spliff_verify::small_links::tie_rows(&vk.srel);
    let matrix = (rows + 2).next_power_of_two().ilog2() as usize + 1;
    let pairs = &p.sumcheck_rounds[..p.sumcheck_rounds.len() - matrix];
    let mut cursor = E4Cursor::new(pairs);
    let mut values: Vec<_> = (0..4 * pairs.len())
        .map(|_| cursor.next_e4().unwrap())
        .collect();
    // The last pair is filled with zeros.
    while values.len() % 4 != 1 && values.last() == Some(&E4::ZERO) {
        values.pop();
    }
    values
}

/// With one row the claimed read of a ROM column is the table entry at the
/// private address. The clear link transcript began with that value.
#[test]
fn direct_linked_receipt_hides_a_one_row_rom_read() {
    let s = lookup_relation();
    assert!(spliff_verify::links::required(&s));
    let vk = VerifierKey::from_srel(s.clone());
    let engine = CpuEngine::new();
    let profile = TerminalProfile::default();
    let stmt = counted(&s, &[], &[], &[1]);
    let mut lengths = vec![];
    for addr in [5usize, 14] {
        let prove = || {
            try_prove_hiding(
                &engine,
                &s,
                &stmt,
                &[&Lookup(addr)],
                PrivacyMode::ZkConstantTime,
                profile,
            )
            .expect("a small linked relation has a masked format")
        };
        let (first, second) = (prove(), prove());
        for receipt in [&first, &second] {
            assert!(vk.masks_transcript(receipt));
            assert!(vk.verify_hiding(&stmt, receipt, profile));
        }
        let a = link_messages(&vk, &stmt, &first);
        let b = link_messages(&vk, &stmt, &second);
        let entry = E4::from_scalar(rom_entry(addr) as u64);
        assert!(a[0] != entry && b[0] != entry);
        assert!(!a.contains(&entry) && !b.contains(&entry));
        // Every message carries a pad of its own: none repeats between
        // two receipts of the same witness.
        assert_eq!(a.len(), b.len());
        assert!(a.len() > 16);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_ne!(x, y, "link message {i} repeated");
        }
        // The same holds for the root, the ties and the matrix rounds
        // that follow the link messages.
        let (p, q) = (
            SpliffProof::from_bytes(&first).unwrap(),
            SpliffProof::from_bytes(&second).unwrap(),
        );
        assert!(p.cascade_commitments.is_empty());
        assert_ne!(p.root_commitment, q.root_commitment);
        assert_ne!(p.linear_tie_rings, q.linear_tie_rings);
        let matrix = a.len().div_ceil(4);
        assert!(p.sumcheck_rounds.len() > matrix);
        for (x, y) in p.sumcheck_rounds[matrix..]
            .iter()
            .zip(&q.sumcheck_rounds[matrix..])
        {
            assert!(x.0 .0 != y.0 .0 && x.1 .0 != y.1 .0);
        }
        lengths.push(a.len());
    }
    // The schedule does not depend on the witness.
    assert_eq!(lengths[0], lengths[1]);
}

#[test]
fn every_link_message_of_a_direct_receipt_is_bound() {
    let s = lookup_relation();
    let vk = VerifierKey::from_srel(s.clone());
    let stmt = counted(&s, &[], &[], &[1]);
    let receipt = try_prove_hiding(
        &CpuEngine::new(),
        &s,
        &stmt,
        &[&Lookup(9)],
        PrivacyMode::ZkConstantTime,
        TerminalProfile::default(),
    )
    .unwrap();
    assert!(vk.verify(&stmt, &receipt));
    let count = link_messages(&vk, &stmt, &receipt).len();
    let parsed = SpliffProof::from_bytes(&receipt).unwrap();
    for i in 0..count {
        let mut bad = parsed.clone();
        let pair = &mut bad.sumcheck_rounds[i / 4];
        let slot = if i / 2 % 2 == 0 {
            &mut pair.0
        } else {
            &mut pair.1
        };
        let limb = &mut slot.0[4 * (i % 2)];
        *limb = spliff_core::field::add60(*limb, 1);
        assert!(!vk.verify(&stmt, &bad.to_bytes()), "link message {i} is free");
    }
    // A receipt for another address does not verify under a statement it
    // was not made for, and the format tag alone decides nothing else.
    assert!(!vk.verify(&counted(&s, &[], b"other", &[1]), &receipt));
    let mut folded_header = spliff_core::PROOF_MAGIC.to_vec();
    folded_header.extend([0; 64]);
    folded_header.extend([TerminalProfile::default() as u8, 4]);
    assert!(vk.masks_transcript(&folded_header));
    assert!(!vk.verify_hiding(&stmt, &folded_header, TerminalProfile::default()));
}
