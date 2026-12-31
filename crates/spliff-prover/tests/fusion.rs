use spliff_core::srel::{Port, WireLink};
use spliff_core::{
    BitSliceOp, HotwireLinkSpec, OneHotChunkSpec as Chunk, PrivacyMode, ShoutRomSpec, SrelBundle,
    TableSpec, TwistMemSpec, VirtualOperandSpec,
};
use spliff_prover::{links, TableInputStream};
use spliff_verify::{
    links::{
        fold::{Layout, TAU},
        verify_explicit, MAGIC,
    },
    VerifierKey,
};
use std::time::Instant;

#[test]
fn rv64im_standalone() {
    let cpu = spliff_cpu::CpuEngine::scalar();
    for (guest, n) in [("sha256", 1024), ("sha256", 7000), ("mul_chain50", 65536)] {
        let w = spliff_apps::rv64im::execute(guest, n).unwrap();
        assert!(w.srel.tables.len() > 1);
        let hw = w.srel.hotwire.as_ref().unwrap();
        assert!(!hw.regions.is_empty() && !hw.bindings.is_empty());
        for name in ["block_step", "retirement_index"] {
            assert!(w.srel.twist_memories.iter().any(|mem| mem.name == name));
        }
        // Only variable image reads require a ROM. Short traces and
        // arithmetic-only guests can resolve all reads as literals.
        if guest == "sha256" && n == 7000 {
            assert!(!w.srel.shout_roms.is_empty());
        }
        let vk = VerifierKey::from_srel(w.srel.clone());
        let now = Instant::now();
        let proof = spliff_prover::try_prove_relation(
            &cpu,
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkStructuralZeroSkip,
        )
        .unwrap();
        let prove = now.elapsed();
        let parsed = spliff_core::SpliffProof::from_bytes(&proof).expect("expected standalone SPLF60");
        assert!(!parsed.needs_replay());
        vk.warm_folded();
        let start = Instant::now();
        assert!(vk.verify(&w.statement, &proof));
        eprintln!(
            "{guest} {n} retirements, {} tables, {} bytes (cols={}), prove {prove:?}, verify {:?}",
            w.srel.tables.len(),
            proof.len(),
            parsed.columns,
            start.elapsed()
        );
        assert!(!vk.verify(&[], &proof));
    }
}

struct Rows {
    n: usize,
    base: usize,
    corrupt: bool,
}
impl TableInputStream for Rows {
    fn total_rows(&self) -> u64 {
        self.n as u64
    }
    fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
        let pitch = n.div_ceil(32);
        for i in 0..n {
            let j = self.base + start as usize + i;
            let mut set = |v: usize| h[v * pitch + i / 32] |= 1 << (i % 32);
            set(j % 4);
            set(4 + j / 4 % 4);
            set(8 + j % 3);
            if j % 2 == 1 {
                set(12)
            }
            if j % 2 == 0 {
                set(13)
            }
            if j % 3 != 0 {
                set(14)
            }
            // The RAM increments addresses 1 and 2 once per three
            // cycles. Virtual reads use the next address, before writing.
            let xor = (j & 3) ^ ((j >> 2) & 3);
            let old = if j % 3 == 0 { 0 } else { j / 3 };
            let next = if j % 3 == 2 { 0 } else { j / 3 };
            for (base, value) in [(15, xor), (17, old), (19, next)] {
                for bit in 0..2 {
                    if value >> bit & 1 != 0 {
                        set(base + bit);
                    }
                }
            }
            if self.corrupt && i == 0 {
                set((j + 1) % 4)
            }
        }
    }
}
/// Linked relations state their row counts in the trailer.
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

fn chunk(base_wire: u32) -> Chunk {
    Chunk {
        base_wire,
        log_width: 2,
    }
}
fn table() -> TableSpec {
    TableSpec {
        name: "events".into(),
        num_wires: 23,
        num_hints: 21,
        public_ties: 0,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: (0..21)
            .map(|i| BitSliceOp::Hint {
                dst: 2 + i,
                hint_idx: i,
            })
            .collect(),
    }
}
fn bundle() -> SrelBundle {
    let ptr = vec![chunk(2), chunk(6)];
    SrelBundle {
        name: "mixed".into(),
        tables: vec![table(), table(), table()],
        shout_roms: vec![ShoutRomSpec {
            name: "xor".into(),
            reader_table: 1,
            log_entries: 4,
            virtual_out_id: 1,
            value_cols: vec![(0..16).map(|i| (i & 3) ^ (i >> 2)).collect()],
            addr_chunks: ptr.clone(),
        }],
        twist_memories: vec![TwistMemSpec {
            name: "words".into(),
            log_cells: 2,
            block_words: 2,
            accessor_table: 2,
            addr_chunks: vec![chunk(10)],
            delta_wires: vec![(16, 1)],
        }],
        hotwire: Some(HotwireLinkSpec {
            regions: vec![
                (0, ptr.clone(), vec![14], vec![15]),
                (1, ptr, vec![14], vec![15]),
            ],
            bindings: vec![
                WireLink::Memory(0, 19, 2),
                WireLink::Virtual {
                    read_index: 0,
                    dst: Port(1, 0, 21),
                    bits: 2,
                },
                WireLink::Rom(0, 0, 17, 2),
            ],
            virtual_reads: vec![VirtualOperandSpec {
                source_table: 1,
                target_space: 0,
                word_offset: 1,
            }],
        }),
    }
}

#[test]
fn direct_links_share_physical_offsets_and_statement_counts() {
    let mut s = bundle();
    // These unary columns add no messages alongside the nonlinear reads.
    s.shout_roms.push(ShoutRomSpec {
        name: "digit".into(),
        reader_table: 1,
        log_entries: 2,
        virtual_out_id: 2,
        value_cols: vec![],
        addr_chunks: vec![chunk(2)],
    });
    s.shout_roms.push(ShoutRomSpec {
        name: "constants".into(),
        reader_table: 1,
        log_entries: 0,
        virtual_out_id: 3,
        value_cols: vec![],
        addr_chunks: vec![],
    });
    let rows = |base, n| Rows {
        base,
        n,
        corrupt: false,
    };
    let (a, b, ram) = (rows(0, 5), rows(5, 6), rows(0, 11));
    let mut stmt = b"SPLIFF-APP\x01".to_vec();
    stmt.extend((s.name.len() as u32).to_le_bytes());
    stmt.extend(s.name.as_bytes());
    stmt.extend(0u64.to_le_bytes());
    for n in [5u64, 6, 11] {
        stmt.extend(n.to_le_bytes());
    }
    let proof = spliff_prover::try_prove_relation(
        &spliff_cpu::CpuEngine::scalar(),
        &s,
        &stmt,
        &[&a, &b, &ram],
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    let parsed = spliff_core::SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(parsed.columns, 1);
    let compile = |stmt: &[u8]| spliff_verify::relation::compile_packed(&s, &parsed.tables, stmt);
    let (sys, layout) = compile(&stmt).unwrap();
    assert_eq!(sys.coords, 22 * 23);
    assert_eq!(layout.unwrap().offsets, [0, 5 * 23, 11 * 23]);
    let vk = VerifierKey::from_srel(s.clone());
    assert!(vk.verify(&stmt, &proof));

    // The same pointer wires are already covered by the nonlinear
    // ROM. Four extra E4 values would fill a complete wire pair even
    // when the number of messages in the link protocol changes.
    let baseline = bundle();
    let other = spliff_prover::try_prove_relation(
        &spliff_cpu::CpuEngine::scalar(),
        &baseline,
        &stmt,
        &[&a, &b, &ram],
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    assert!(VerifierKey::from_srel(baseline).verify(&stmt, &other));
    let other = spliff_core::SpliffProof::from_bytes(&other).unwrap();
    assert_eq!(parsed.sumcheck_rounds.len(), other.sumcheck_rounds.len());
    let mut bad = parsed.clone();
    let (first, _) = &mut bad.sumcheck_rounds[0];
    first.0[0] ^= 1;
    assert!(!vk.verify(&stmt, &bad.to_bytes()));
    *stmt.last_mut().unwrap() ^= 1;
    assert!(compile(&stmt).is_none());
    assert!(Layout::new(&s, vec![5, 6, 11], &stmt).is_none());
}

/// Hotwire coverage and states, a Twist memory, a two-digit Shout ROM and
/// an operand read all run in the link transcript of this direct receipt.
/// It is sent under pads committed by the root: a second receipt of the
/// same rows repeats no message, and every message is bound.
#[test]
fn direct_mixed_link_transcript_is_masked_and_bound() {
    use spliff_core::{SpliffProof, E4};
    use spliff_verify::{pcs::E4Cursor, small_links};

    let s = bundle();
    let rows = |base, n| Rows {
        base,
        n,
        corrupt: false,
    };
    let (a, b, ram) = (rows(0, 5), rows(5, 6), rows(0, 11));
    let mut stmt = b"SPLIFF-APP\x01".to_vec();
    stmt.extend((s.name.len() as u32).to_le_bytes());
    stmt.extend(s.name.as_bytes());
    stmt.extend(0u64.to_le_bytes());
    for n in [5u64, 6, 11] {
        stmt.extend(n.to_le_bytes());
    }
    let vk = VerifierKey::from_srel(s.clone());
    let prove = || {
        let receipt = spliff_prover::try_prove_relation(
            &spliff_cpu::CpuEngine::scalar(),
            &s,
            &stmt,
            &[&a, &b, &ram],
            PrivacyMode::ZkConstantTime,
        )
        .unwrap();
        assert!(vk.verify(&stmt, &receipt));
        let parsed = SpliffProof::from_bytes(&receipt).unwrap();
        assert_eq!(parsed.columns, 1);
        parsed
    };
    let (first, second) = (prove(), prove());
    let (sys, layout) =
        spliff_verify::relation::compile_packed(&s, &first.tables, &stmt).unwrap();
    let layout = layout.unwrap();
    let pads = small_links::pad_count(&s, &layout).unwrap();
    let matrix = (sys.equations.len() + small_links::tie_rows(&s) + 2)
        .next_power_of_two()
        .ilog2() as usize
        + 1;
    let pairs = first.sumcheck_rounds.len() - matrix;
    let messages = |p: &SpliffProof| {
        let mut cursor = E4Cursor::new(&p.sumcheck_rounds[..pairs]);
        let mut values: Vec<E4> = (0..4 * pairs).map(|_| cursor.next_e4().unwrap()).collect();
        while values.last() == Some(&E4::ZERO) {
            values.pop();
        }
        values
    };
    let (x, y) = (messages(&first), messages(&second));
    eprintln!("mixed direct links: {} messages, {pads} pads", x.len());
    assert_eq!(x.len(), y.len());
    assert!(x.len() > 4 * (pairs - 1));
    // A pad for every message but the sent final evaluations, which reuse
    // the pad of their masking variable.
    assert!(pads >= x.len() / 2 && pads <= x.len());
    for (i, (u, v)) in x.iter().zip(&y).enumerate() {
        assert_ne!(u, v, "link message {i} repeated");
    }
    // The root, the ties and the matrix rounds are fresh as well.
    assert!(first.cascade_commitments.is_empty());
    assert_ne!(first.root_commitment, second.root_commitment);
    assert_ne!(first.linear_tie_rings, second.linear_tie_rings);
    for (u, v) in first.sumcheck_rounds[pairs..]
        .iter()
        .zip(&second.sumcheck_rounds[pairs..])
    {
        assert!(u.0 .0 != v.0 .0 && u.1 .0 != v.1 .0);
    }
    for i in 0..x.len() {
        let mut bad = first.clone();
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
}

/// The hiding link schedule of a folded layout, counted without a witness.
/// A hiding folded format has to commit this many E4 pads before the link
/// challenges: one per column partial plus the read, round and final pads.
#[test]
fn hiding_link_pad_count_for_folded_rv64im() {
    use spliff_verify::links::protocol::pad_count;
    let w = spliff_apps::rv64im::execute("sha256", 1024).unwrap();
    let counts: Vec<usize> = w
        .streams()
        .iter()
        .map(|s| s.total_rows() as usize)
        .collect();
    let l = Layout::for_folded(&w.srel, counts.clone(), &w.statement, false).unwrap();
    let pads = pad_count(&w.srel, &l).unwrap();
    eprintln!(
        "rv64im sha256/1024: {} tables, K = {}, row bits {}, index bits {}, {pads} link pads",
        counts.len(),
        l.k,
        l.row_bits,
        l.index_bits
    );
    assert!(pads > l.k && pads < 1 << 16);
    // The count is a function of the public shape alone.
    assert_eq!(pad_count(&w.srel, &l), Some(pads));
}

#[test]
fn packed_link_padding_must_be_zero() {
    use spliff_core::Slot8;
    use spliff_verify::pcs::E4Cursor;

    for used in 1..4 {
        let valid = |pair| {
            let input = [pair];
            let mut cursor = E4Cursor::new(&input);
            for _ in 0..used {
                cursor.next_e4().unwrap();
            }
            cursor.finish().is_some()
        };
        let mut pair = (Slot8::ZERO, Slot8::ZERO);
        assert!(valid(pair));
        let slot = if used < 2 { &mut pair.0 } else { &mut pair.1 };
        slot.0[4 * (used % 2)] = 1;
        assert!(!valid(pair));
    }
}

#[test]
fn mixed_fixed_bindings_and_rom_consumer() {
    let mut s = bundle();
    // Wire 14 is the low address bit in all three tables.
    s.shout_roms[0].value_cols[0] = (0..16).map(|i| i & 1).collect();
    let rows = |base, n| Rows {
        base,
        n,
        corrupt: false,
    };
    let (a, b, ram) = (rows(0, 5), rows(5, 6), rows(0, 11));
    let inputs: [&dyn TableInputStream; 3] = [&a, &b, &ram];
    for count in [1023, 1024] {
        let bindings = &mut s.hotwire.as_mut().unwrap().bindings;
        bindings.truncate(2);
        for i in 0..count {
            if i == 511 {
                bindings.push(WireLink::Rom(0, 0, 14, 1));
            }
            bindings.push(if i % 2 == 0 {
                WireLink::Pin(Port(0, i % 5, 14), 1, u64::from(i % 5 & 1))
            } else {
                WireLink::Copy(Port(1, i % 6, 14), Port(2, 5 + i % 6, 14), 1)
            });
        }
        let stmt = counted(&s, &[], &[5, 6, 11]);
        let proof = links::prove(&s, &stmt, &inputs).unwrap();
        let vk = VerifierKey::from_srel(s.clone());
        assert!(verify_explicit(&vk, &stmt, &proof));
        *s.hotwire.as_mut().unwrap().bindings.last_mut().unwrap() =
            WireLink::Pin(Port(0, 0, 14), 1, 1);
        assert!(links::prove(&s, &stmt, &inputs).is_err());
    }
}

#[test]
fn adjacent_regions_offsets_and_corruptions() {
    let s = bundle();
    let a = Rows {
        base: 0,
        n: 5,
        corrupt: false,
    };
    let b = Rows {
        base: 5,
        n: 6,
        corrupt: false,
    };
    let ram = Rows {
        base: 0,
        n: 11,
        corrupt: false,
    };
    let stmt = &counted(&s, &[], &[5, 6, 11])[..];
    let mut proof = links::prove(&s, stmt, &[&a, &b, &ram]).unwrap();
    let vk = VerifierKey::from_srel(s.clone());
    assert!(verify_explicit(&vk, stmt, &proof));
    assert!(!vk.verify(stmt, &proof));
    let bound =
        VerifierKey::from_srel(s.clone()).with_fold_binding(spliff_verify::cascade::FoldBinding {
            vk_digest: vk.vk_digest,
            statement_digest: *blake3::hash(stmt).as_bytes(),
            tables: vec![],
            path: [0; 64],
            image: vec![],
        });
    assert!(!verify_explicit(&bound, stmt, &proof));
    let l = Layout::new(&s, vec![5, 6, 11], stmt).unwrap();
    let cm = 72 + 3 * 8;
    let y = cm + l.k * spliff_core::b4::IMAGE * 4;
    let g = y + l.k * 256 * 4;
    let sc = g + 2 * l.k * (l.k + 1);
    const E4_BYTES: usize = 4 * 8;
    let projection = 3 * E4_BYTES * l.m.next_power_of_two().ilog2() as usize;
    let z = proof.len() - projection - 2 * TAU * l.m;
    // Index (15), address and time (21), row grid and terminal forms
    // (16 + 16), followed by one E4 partial for each column.
    assert_eq!(z - sc, (15 + 21 + 16 + 16 + l.k) * E4_BYTES);
    let mut noncanonical = proof.clone();
    noncanonical[sc + 24..sc + 32].copy_from_slice(&spliff_core::P60.to_le_bytes());
    assert!(!verify_explicit(&vk, stmt, &noncanonical));
    for pos in [
        0,
        9,
        43,
        72,
        cm,
        y,
        g,
        g + 4,
        sc,
        sc + E4_BYTES,
        z - l.k * E4_BYTES,
        z - 1,
        z,
        z + 36,
        proof.len() - 1,
    ] {
        proof[pos] ^= 1;
        assert!(
            !verify_explicit(&vk, stmt, &proof),
            "accepted mutation at {pos}"
        );
        proof[pos] ^= 1;
    }
    assert!(!verify_explicit(&vk, stmt, &proof[..proof.len() - 1]));
    proof.push(0);
    assert!(!verify_explicit(&vk, stmt, &proof));
    for bad in [
        Rows {
            base: 4,
            n: 6,
            corrupt: false,
        },
        Rows {
            base: 6,
            n: 6,
            corrupt: false,
        },
        Rows {
            base: 5,
            n: 6,
            corrupt: true,
        },
    ] {
        assert!(links::prove(&s, stmt, &[&a, &bad, &ram]).is_err());
    }
    let mut broken = s.clone();
    broken.hotwire.as_mut().unwrap().regions[1].2 = vec![15];
    assert!(links::prove(&broken, stmt, &[&a, &b, &ram]).is_err());
    // Exercise the same consumers in the packed folded prover and
    // through the public verifier with a round-tripped verification key.
    let profile = spliff_core::TerminalProfile::ZeroAbortZk;
    let key = VerifierKey::from_srel(SrelBundle::decode(&s.encode()).unwrap());
    let folded =
        spliff_prover::folded::prove_folded_standalone(&key, stmt, &[&a, &b, &ram], profile)
            .unwrap();
    assert!(key.verify_with_profile(stmt, &folded, profile));
    let mut parsed = spliff_core::SpliffProof::from_bytes(&folded).unwrap();
    for summary in &mut parsed.tables {
        summary.stage1_digest = [0; 32];
    }
    assert!(!key.verify(stmt, &parsed.to_bytes()));

    // A valid destination with the wrong contents must fail the equation.
    broken = s.clone();
    broken.hotwire.as_mut().unwrap().bindings[1] = WireLink::Virtual {
        read_index: 0,
        dst: Port(1, 0, 19),
        bits: 2,
    };
    assert!(Layout::new(&broken, vec![5, 6, 11], stmt).is_some());
    assert!(links::prove(&broken, stmt, &[&a, &b, &ram]).is_err());
    broken = s;
    broken.hotwire.as_mut().unwrap().virtual_reads[0].word_offset = 2;
    assert!(links::prove(&broken, stmt, &[&a, &b, &ram]).is_err());
}
#[test]
fn read_consumers_are_required_in_both_layouts() {
    use spliff_core::TableFoldSummary;
    let tables: Vec<_> = [5, 6, 11]
        .into_iter()
        .enumerate()
        .map(|(i, active_rows)| TableFoldSummary {
            table_idx: i as u16,
            active_rows,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0; 32],
        })
        .collect();
    let reject = |s: &SrelBundle| {
        assert!(Layout::for_folded(s, vec![5, 6, 11], &[], false).is_none());
        assert!(spliff_verify::small_links::layout(s, &tables, &[]).is_none());
    };
    for i in 0..3 {
        let mut s = bundle();
        s.hotwire.as_mut().unwrap().bindings.remove(i);
        reject(&s);
    }
    let mut s = bundle();
    s.shout_roms[0].value_cols.push(vec![0; 16]);
    reject(&s);
    s.hotwire = None;
    reject(&s);
    for value in [-1, 4, spliff_core::P60 as i64 + 1] {
        let mut s = bundle();
        s.shout_roms[0].value_cols[0][15] = value;
        reject(&s);
    }
    for (read_index, dst, bits) in [
        (1, Port(1, 0, 21), 2),
        (0, Port(0, 0, 21), 2),
        (0, Port(1, 1, 21), 2),
        (0, Port(1, 0, 22), 2),
        (0, Port(1, 0, 21), 0),
    ] {
        let mut s = bundle();
        s.hotwire.as_mut().unwrap().bindings[1] = WireLink::Virtual {
            read_index,
            dst,
            bits,
        };
        reject(&s);
    }
}

#[test]
fn unary_rom_has_no_sumcheck_payload() {
    let mut s = bundle();
    s.tables.truncate(1);
    s.hotwire = None;
    s.twist_memories.clear();
    let r = &mut s.shout_roms[0];
    r.reader_table = 0;
    r.log_entries = 2;
    r.addr_chunks = vec![chunk(2)];
    r.value_cols = vec![];
    let a = Rows {
        base: 0,
        n: 257,
        corrupt: false,
    };
    let stmt = counted(&s, &[], &[257]);
    let l = Layout::new(&s, vec![257], &stmt).unwrap();
    let mut proof = links::prove(&s, &stmt, &[&a]).unwrap();
    let vk = VerifierKey::from_srel(s);
    assert!(proof.starts_with(MAGIC));
    assert_eq!(
        proof.len(),
        80 + 4 * l.k * (spliff_core::b4::IMAGE + 256) + 2 * l.k * (l.k + 1) + 2 * TAU * l.m
    );
    assert!(verify_explicit(&vk, &stmt, &proof));
    *proof.last_mut().unwrap() ^= 1;
    assert!(!verify_explicit(&vk, &stmt, &proof));
    assert!(links::prove(&vk.srel, &stmt, &[&Rows { corrupt: true, ..a }]).is_err());
}

struct ByteRows {
    bad: bool,
}
impl TableInputStream for ByteRows {
    fn total_rows(&self) -> u64 {
        257
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        let pitch = n.div_ceil(32);
        for u in 0..n {
            let i = start as usize + u;
            p[u] = (i % 2) as u32;
            for bit in [i % 256, 256 + (255 - i % 256)] {
                h[bit * pitch + u / 32] |= 1 << (u % 32);
            }
            if self.bad && i == 256 {
                h[255 * pitch + u / 32] |= 1 << (u % 32);
            }
        }
    }
}

#[test]
fn byte_ports_and_real_two_byte_rom() {
    use spliff_core::srel::SparseRow;
    let chunks = vec![
        Chunk {
            base_wire: 3,
            log_width: 8,
        },
        Chunk {
            base_wire: 259,
            log_width: 8,
        },
    ];
    let mut schedule: Vec<_> = (0..512)
        .map(|i| BitSliceOp::Hint {
            dst: 3 + i,
            hint_idx: i,
        })
        .collect();
    schedule.push(BitSliceOp::And {
        dst: 515,
        a: 2,
        b: 4,
    });
    let spec = TableSpec {
        name: "bytes".into(),
        num_wires: 516,
        num_hints: 512,
        public_ties: 1,
        onehot_chunks: chunks.clone(),
        forward_schedule: schedule,
        constraints: vec![
            SparseRow::product(vec![(515, 1)], 2, 4),
            SparseRow::affine_bit(vec![(3, 1), (4, 1)]),
            SparseRow::linear(vec![(3, 1), (514, -1)]),
        ],
    };
    let mut s = SrelBundle {
        name: "byte-test".into(),
        tables: vec![spec],
        shout_roms: vec![ShoutRomSpec {
            name: "opcode".into(),
            reader_table: 0,
            log_entries: 8,
            virtual_out_id: 0,
            addr_chunks: chunks[..1].to_vec(),
            value_cols: vec![],
        }],
        hotwire: None,
        twist_memories: vec![],
    };
    let mut public = [0xaa; 33];
    public[32] = 0;
    let mut statement = counted(&s, &public, &[257]);
    let rows = ByteRows { bad: false };
    for pair in [false, true] {
        if pair {
            // Complementary bytes have XOR 255. Bind all eight output bits.
            s.hotwire = Some(HotwireLinkSpec {
                regions: vec![],
                virtual_reads: vec![],
                bindings: vec![WireLink::Rom(1, 0, 516, 8)],
            });
            s.tables[0].num_wires += 8;
            for dst in 516..524 {
                s.tables[0]
                    .forward_schedule
                    .push(BitSliceOp::Not { dst, a: 0 });
            }
            s.shout_roms.push(ShoutRomSpec {
                name: "byte_pair".into(),
                reader_table: 0,
                log_entries: 16,
                virtual_out_id: 1,
                addr_chunks: chunks.clone(),
                value_cols: vec![(0..65536).map(|i| (i & 255) ^ (i >> 8)).collect()],
            });
        }
        let proof = links::prove(&s, &statement, &[&rows]).unwrap();
        let vk = VerifierKey::from_srel(s.clone());
        assert!(verify_explicit(&vk, &statement, &proof));
        if !pair {
            let l = Layout::new(&s, vec![257], &statement).unwrap();
            assert_eq!(
                proof.len(),
                80 + 4 * l.k * (spliff_core::b4::IMAGE + 256) + 2 * l.k * (l.k + 1) + 2 * TAU * l.m
            );
        }
    }
    assert!(links::prove(&s, &statement, &[&ByteRows { bad: true }]).is_err());
    statement[0] ^= 1;
    assert!(links::prove(&s, &statement, &[&rows]).is_err());
}

#[test]
fn engine_shared_fold_matches_reference() {
    let s = bundle();
    let a = Rows {
        base: 0,
        n: 5,
        corrupt: false,
    };
    let b = Rows {
        base: 5,
        n: 6,
        corrupt: false,
    };
    let ram = Rows {
        base: 0,
        n: 11,
        corrupt: false,
    };
    let streams: [&dyn TableInputStream; 3] = [&a, &b, &ram];
    let stmt = counted(&s, &[], &[5, 6, 11]);
    let reference = links::prove(&s, &stmt, &streams).unwrap();
    let cpu = spliff_cpu::CpuEngine::new();
    let mode = PrivacyMode::ZkConstantTime;
    let out = links::prove_with_engine(&cpu, &s, &stmt, &streams, mode).unwrap();
    assert!(reference == out);
    let fold = links::stage1(&cpu, &s, &stmt, &streams, mode).unwrap();
    let k = fold.alpha.len();
    assert_eq!(k, 16);
    assert_eq!(fold.z.len(), 3 * 23);
    assert_eq!(fold.y.len(), 256 * k);
    assert_eq!(fold.gram.len(), k * (k + 1) / 2);
    let mut at = 72 + 8 * 3;
    for v in fold
        .images
        .iter()
        .copied()
        .chain(fold.y.iter().map(|&x| x as u32))
        .chain(fold.gram.into_iter().map(|v| u32::try_from(v).unwrap()))
    {
        assert_eq!(v.to_le_bytes(), out[at..at + 4]);
        at += 4;
    }
    assert!(links::prove_with_engine(
        &cpu,
        &s,
        &stmt,
        &[&a, &Rows { corrupt: true, ..b }, &ram],
        mode
    )
    .is_err());
}

#[test]
fn final_panel_changes_shared_challenge_and_affine_gram() {
    use spliff_core::srel::SparseRow;
    struct Tail(bool);
    impl TableInputStream for Tail {
        fn total_rows(&self) -> u64 {
            129
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                if self.0 && start + i as u64 == 128 {
                    h[i / 32] |= 1 << (i % 32);
                }
            }
        }
    }
    let mut s = SrelBundle {
        name: "tail".into(),
        tables: vec![TableSpec {
            name: "one minus hint".into(),
            num_wires: 3,
            num_hints: 1,
            public_ties: 0,
            onehot_chunks: vec![],
            constraints: vec![SparseRow::affine_bit(vec![(1, 1), (2, -1)])],
            forward_schedule: vec![BitSliceOp::Hint {
                dst: 2,
                hint_idx: 0,
            }],
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let cpu = spliff_cpu::CpuEngine::new();
    let mode = PrivacyMode::ZkConstantTime;
    let a = links::stage1(&cpu, &s, &[], &[&Tail(false)], mode).unwrap();
    let b = links::stage1(&cpu, &s, &[], &[&Tail(true)], mode).unwrap();
    assert_eq!(a.gram.len(), 8256);
    // Full block contributes two ones, the partial block three
    // physical/complement pairs plus the virtual affine row.
    assert_eq!(&a.gram[..3], &[6, 2, 2]);
    assert_eq!(&b.gram[..3], &[5, 2, 2]);
    assert_ne!(a.alpha, b.alpha);
    assert_ne!(a.y, b.y);
    assert_eq!(b.z[5], b.alpha[0]);
    s.tables[0].constraints[0] = SparseRow::affine_bit(vec![(2, -1)]);
    assert!(matches!(
        links::stage1(&cpu, &s, &[], &[&Tail(true)], mode),
        Err(spliff_prover::ProveError::InvalidRow)
    ));
}
