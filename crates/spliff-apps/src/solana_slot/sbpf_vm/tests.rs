use super::*;
use spliff_verify::VerifierKey;

fn index(w: &Witness, name: &str) -> usize {
    w.srel.tables.iter().position(|t| t.name == name).unwrap()
}

struct Flip<'a> {
    input: &'a dyn TableInputStream,
    hints: Vec<usize>,
    public: Option<usize>,
    row: u64,
}
impl TableInputStream for Flip<'_> {
    fn total_rows(&self) -> u64 {
        self.input.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        self.input.fill_batch(start, n, p, h);
        if (start..start + n as u64).contains(&self.row) {
            let i = (self.row - start) as usize;
            for &bit in &self.hints {
                h[bit * n.div_ceil(32) + i / 32] ^= 1 << (i % 32);
            }
            if let Some(b) = self.public {
                p[i * (p.len() / n) + b / 32] ^= 1 << (b % 32);
            }
        }
    }
}

fn reject(
    w: &Witness,
    proof: &[u8],
    id: usize,
    flip: Flip<'_>,
    claim_bit: Option<usize>,
    local: bool,
) {
    let t = &w.srel.tables[id];
    let mut p = vec![0; t.public_ties.div_ceil(32) as usize];
    let mut h = vec![0; t.num_hints as usize];
    flip.fill_batch(flip.row, 1, &mut p, &mut h);
    let public = (0..t.public_ties as usize)
        .map(|j| p[j / 32] >> (j % 32) & 1 != 0)
        .collect::<Vec<_>>();
    let hints = h.iter().map(|&v| v != 0).collect::<Vec<_>>();
    assert_eq!(
        t.check_forward_satisfies_matrix(&public, &hints),
        local,
        "{}",
        t.name
    );
    let mut inputs = w.streams();
    inputs[id] = &flip;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let mut claim = w.statement.clone();
    let probe;
    if let Some(bit) = claim_bit {
        claim[bit / 8] ^= 1 << (bit % 8);
        assert!(!vk.verify(&claim, proof), "{} changed public claim", t.name);
        if flip.public.is_none() {
            let i = index(w, "retired_bits");
            probe = Flip {
                input: &*w.streams[i],
                row: 0,
                hints: vec![bit - 64],
                public: Some(bit - 64),
            };
            inputs[i] = &probe;
        }
    }
    let backend = spliff_cpu::composite::CompositeEngine::new(2);
    use spliff_prover::ProveError;
    match spliff_prover::try_prove_relation(
        &backend,
        &w.srel,
        &claim,
        &inputs,
        spliff_core::PrivacyMode::ZkConstantTime,
    ) {
        Ok(forged) => assert!(!vk.verify(&claim, &forged), "accepted forged {}", t.name),
        Err(ProveError::InvalidRow | ProveError::Sumcheck) => (),
        Err(e) => panic!("unexpected rejection reason {e:?}"),
    }
}

// Exercise the public link protocol on a small synthetic trace. The high
// bits discarded by wrapping MUL must still agree with their product link.
#[test]
fn sbpf_vm_compact_links() -> Result<()> {
    use spliff_prover::{links, ProveError};
    let text = assemble(&[
        (0xb7, 0, 0, 0, -17),
        (0xd6, 0, 0, 0, 3),
        (0x9f, 10, 0, -9, 0),
        (0x9c, 2, 10, -9, 0),
        (0xfe, 0, 2, 0, 0),
        (0xaf, 0, 2, 0, 0),
        (0x96, 0, 0, 0, -1),
        (0x15, 0, 0, 1, 5),
        (0xb7, 0, 0, 0, 0),
        (0x95, 0, 0, 0, 0),
    ]);
    let w = execute(&text, Version::V2, 10)?;
    assert_eq!(word_at(&w.statement, 0), 5);
    let tables = &w.srel.tables;
    assert!(tables
        .iter()
        .all(|t| t.constraints.iter().all(SparseRow::is_linear)));
    let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
    let proof = links::prove(&w.srel, &w.statement, &w.streams()).unwrap();
    assert!(spliff_verify::links::verify_explicit(
        &vk,
        &w.statement,
        &proof
    ));

    let hw = w.srel.hotwire.as_ref().unwrap();
    let (id, bit) = hw
        .bindings
        .iter()
        .find_map(|link| match *link {
            WireLink::Product {
                table,
                out,
                a_bits: 16,
                b_bits: 16,
                ..
            } => Some((table as usize, out + 31)),
            _ => None,
        })
        .unwrap();
    let mut row = crate::tests::check_row(&w, id, 0);
    row[bit as usize] ^= true;
    assert!(tables[id].check_assignment(&row));
    let flip = Flip {
        input: &*w.streams[id],
        row: 0,
        hints: vec![(bit - 2) as usize],
        public: None,
    };
    let mut streams = w.streams();
    streams[id] = &flip;
    assert!(matches!(
        links::prove(&w.srel, &w.statement, &streams),
        Err(ProveError::Sumcheck | ProveError::InvalidRow)
    ));

    // In a full division even the product starting at bit 69 is checked.
    let (id, bit) = hw
        .bindings
        .iter()
        .rev()
        .find_map(|link| match *link {
            WireLink::Product {
                table,
                out,
                a_bits: 27,
                b_bits: 32,
                ..
            } => Some((table as usize, out)),
            _ => None,
        })
        .unwrap();
    let mut row = crate::tests::check_row(&w, id, 0);
    row[bit as usize] ^= true;
    assert!(!tables[id].check_assignment(&row));

    // A partial request must rebase the first lane and clear all tail bits.
    let slabs = Slabs::pack(97, 65, |i, row| {
        row.put(!(i as u64), 64);
        row.put((i & 1) as u64, 1);
        Ok(())
    })?;
    for (first, n) in [(31, 66usize), (64, 32), (33, 1), (0, 97), (97, 0)] {
        let pitch = n.div_ceil(32);
        let mut hints = vec![!0; 65 * pitch + 1];
        slabs.fill_batch(first, n, &mut [], &mut hints);
        for i in 0..32 * pitch {
            let v = u128::from(first + i as u64);
            let expected = if i < n {
                (v & 1) << 64 | u128::from(!(v as u64))
            } else {
                0
            };
            for j in 0..65 {
                assert_eq!(
                    hints[j * pitch + i / 32] >> (i % 32) & 1,
                    (expected >> j & 1) as u32
                );
            }
        }
        assert_eq!(hints[65 * pitch], 0);
    }
    Ok(())
}

#[test]
fn sbpf_vm_rejects_alu_and_branch() -> Result<()> {
    let mut w = arithmetic()?;
    const TAKEN: u32 = X + 128;
    let cases = [
        ("sbpf_add64", Z),
        ("sbpf_muldiv", Z),
        ("sbpf_branch", TAKEN),
    ];
    // Expose precisely the three attacked bits as claims on a real
    // proof. The normal API only exposes the final return value.
    let mut probe = public_table("retired_bits", 3, 3);
    for i in 0..3 {
        linear(&mut probe, [(2 + i, 1), (5 + i, -1)]);
    }
    let probe_id = w.output_table(probe, 1, Some(vec![0; 4]), 1, |_, r| r.put(0, 3));
    for (i, (name, wire)) in cases.iter().enumerate() {
        let id = index(&w, name);
        assert!(
            w.srel.tables[id]
                .constraints
                .iter()
                .all(SparseRow::is_linear)
                || *name == "sbpf_muldiv"
        );
        tie(
            &mut w,
            Port(id as u16, 0, *wire),
            Port(probe_id, 0, 5 + i as u32),
            1,
        );
    }
    let proof = prove(&w)?;
    assert!(VerifierKey::from_srel(w.srel.clone()).verify(&w.statement, &proof));
    for (i, (name, wire)) in cases.into_iter().enumerate() {
        let id = index(&w, name);
        let mut hints = vec![(wire - 2) as usize];
        if wire == TAKEN {
            // The wrong successor is internally consistent with
            // taking the jump (3 -> 4). The comparison must fail.
            let (_, _, _, next) = w
                .srel
                .hotwire
                .as_ref()
                .unwrap()
                .regions
                .iter()
                .find(|region| usize::from(region.0) == id)
                .unwrap();
            hints.extend(next[..3].iter().map(|&w| (w - 2) as usize));
        }
        reject(
            &w,
            &proof,
            id,
            Flip {
                input: &*w.streams[id],
                hints,
                public: None,
                row: 0,
            },
            Some(64 + i),
            false,
        );
    }
    // Shift the source read without changing its zero increment. Twist
    // must bind both lanes to the most recent write to the register.
    let id = index(&w, "sbpf_registers");
    reject(
        &w,
        &proof,
        id,
        Flip {
            input: &*w.streams[id],
            hints: vec![0, 64],
            public: None,
            row: 4,
        },
        None,
        true,
    );
    // MOV ignores off16, so only a tied ROM column can reject this.
    let id = index(&w, "sbpf_fetch");
    reject(
        &w,
        &proof,
        id,
        Flip {
            input: &*w.streams[id],
            hints: vec![(OFF - 2) as usize],
            public: None,
            row: 0,
        },
        None,
        true,
    );
    Ok(())
}
fn check(w: &Witness) {
    for (id, s) in w.streams().iter().enumerate() {
        for row in 0..s.total_rows() {
            crate::tests::check_row(w, id, row);
        }
    }
}
fn prove(w: &Witness) -> Result<Vec<u8>> {
    let backend = spliff_cpu::composite::CompositeEngine::new(3);
    spliff_prover::try_prove_relation(
        &backend,
        &w.srel,
        &w.statement,
        &w.streams(),
        spliff_core::PrivacyMode::ZkConstantTime,
    )
    .map_err(|e| format!("sBPF prover {e:?}").into())
}
#[test]
fn sbpf_vm_signed_division() -> Result<()> {
    for (version, code, a, b, expected) in [
        (Version::V3, 0x37, -17, 3, (-17i64 as u64) / 3),
        (Version::V3, 0x97, -17, 3, (-17i64 as u64) % 3),
        (
            Version::V2,
            0x56,
            -17,
            -3,
            (-17i64 as u64) / (-3i32 as u32 as u64),
        ),
        (
            Version::V2,
            0x76,
            -17,
            -3,
            (-17i64 as u64) % (-3i32 as u32 as u64),
        ),
        (Version::V2, 0xd6, -17, 3, -5i64 as u64),
        (Version::V2, 0xf6, -17, 3, -2i64 as u64),
        (Version::V2, 0xd6, -17, -3, 5),
        (Version::V2, 0x96, -17, 3, -51i64 as u64),
    ] {
        let text = assemble(&[(0xb7, 0, 0, 0, a), (code, 0, 0, 0, b), (0x95, 0, 0, 0, 0)]);
        let w = execute(&text, version, 3)?;
        assert_eq!(word_at(&w.statement, 0), expected);
        check(&w);
        if code == 0xd6 && b == 3 {
            let proof = prove(&w)?;
            assert!(VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
        }
    }
    for code in [0xd6, 0xf6] {
        let bad = assemble(&[
            (0xb7, 0, 0, 0, 1),
            (0x67, 0, 0, 0, 63),
            (code, 0, 0, 0, -1),
            (0x95, 0, 0, 0, 0),
        ]);
        assert!(execute(&bad, Version::V2, 4).is_err());
    }
    assert!(execute(
        &assemble(&[(0x3f, 0, 0, 0, 0), (0x95, 0, 0, 0, 0)]),
        Version::V3,
        2
    )
    .is_err());
    Ok(())
}
#[test]
fn repeated_instructions_match_fresh_synthesis() -> Result<()> {
    for (version, text) in [
        (
            Version::V2,
            assemble(&[
                (0xb7, 0, 0, 0, -513),
                (0xd6, 0, 0, 0, -3),
                (0xd6, 0, 0, 0, 2),
                (0xf6, 0, 0, 0, -7),
                (0xf6, 0, 0, 0, 3),
                (0x95, 0, 0, 0, 0),
            ]),
        ),
        (
            Version::V3,
            assemble(&[
                (0xb7, 0, 0, 0, -1),
                (0x07, 0, 0, 0, 1),
                (0x07, 0, 0, 0, -3),
                (0x27, 0, 0, 0, 23),
                (0x27, 0, 0, 0, -19),
                (0x7b, 10, 0, -9, 0),
                (0x7b, 10, 0, -17, 0),
                (0x79, 0, 10, -9, 0),
                (0x79, 0, 10, -17, 0),
                (0x15, 0, 0, 0, 0),
                (0x15, 0, 0, 0, 1311),
                (0x95, 0, 0, 0, 0),
            ]),
        ),
    ] {
        let rom = decode(&text, version)?;
        let mut ram = Ram::default();
        let run = run(&rom, version, &mut ram, rom.len())?;
        let time = log(run.steps.len());
        let pc_bits = log(rom.len() + 1).max(3);
        let mut prior = BTreeMap::new();
        for (i, step) in run.steps.iter().enumerate() {
            let op = step.insn.op;
            let mut fresh = Circuit::new(kernel_name(op));
            kernel(&mut fresh, step, pc_bits, time, i)?;
            let cached = prior
                .entry((op, step.equal_branch()))
                .or_insert_with(|| Circuit::new(kernel_name(op)));
            cached.fields.clear();
            kernel(cached, step, pc_bits, time, i)?;
            assert_eq!(cached.fields, fresh.fields);
            assert_eq!(cached.products, fresh.products);
            assert_eq!(cached.t, fresh.t);
            cached.replay = true;
        }
        check(&execute(&text, version, rom.len())?);
    }
    Ok(())
}

#[test]
fn sbpf_vm_limb_carry_comparisons() -> Result<()> {
    for (x, y) in [
        (0, 0),
        (255, 256),
        (u64::MAX, 0),
        (1 << 63, 1),
        (0x8000_0000, 0x7fff_ffff),
        (1 << 32, 0),
    ] {
        for narrow in [false, true] {
            for test in [0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 13] {
                let mut c = Circuit::new("branch");
                let a = c.word(x);
                let b = c.word(y);
                let take = condition(test, narrow, x, y);
                let flag = c.bits(u64::from(take), 1);
                c.branch(a, b, test, narrow, flag.w);
                let mut hints: Vec<_> = c
                    .fields
                    .iter()
                    .flat_map(|&(v, n)| (0..n).map(move |j| v >> j & 1 != 0))
                    .collect();
                assert!(c.t.constraints.iter().all(SparseRow::is_linear));
                assert!(c.t.check_forward_satisfies_matrix(&[], &hints));
                hints[128] ^= true;
                assert!(!c.t.check_forward_satisfies_matrix(&[], &hints));
            }
        }
    }
    Ok(())
}
#[test]
fn sbpf_vm_heap_aliases() -> Result<()> {
    let text = assemble(&[
        (0x18, 2, 0, 0, 0),
        (0, 0, 0, 0, 3),
        (0x7a, 2, 0, 1, -1),
        (0x72, 2, 0, 2, 0x22),
        (0x6a, 2, 0, 3, 0x4433),
        (0x62, 2, 0, 5, 0x08776655),
        (0x71, 3, 2, 2, 0),
        (0x69, 4, 2, 3, 0),
        (0x61, 5, 2, 5, 0),
        (0x79, 0, 2, 1, 0),
        (0x95, 0, 0, 0, 0),
    ]);
    let w = execute(&text, Version::V3, 12)?;
    check(&w);
    assert_eq!(word_at(&w.statement, 0), 0x08776655443322ff);
    let proof = prove(&w)?;
    assert!(VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
    let bad = assemble(&[(0x7a, 10, 0, -7, 1), (0x95, 0, 0, 0, 0)]);
    assert!(execute(&bad, Version::V3, 2).is_err());
    Ok(())
}
#[test]
fn sbpf_vm_sbnk_trace() -> Result<()> {
    let (accounts, mut context) = example(false);
    let extra = Account {
        lamports: 13,
        key: [99; 32],
        owner: [0; 32],
        // 1,025 bytes including metadata. The key straddles a chunk boundary.
        data: vec![17; 952],
    };
    let pre = context.lattice;
    for (a, b) in context
        .lattice
        .iter_mut()
        .zip(xof(&extra.image(), &mut vec![]))
    {
        *a = a.wrapping_add(b);
    }
    let tx = transfer(accounts.clone(), 257, &context, None)?;
    let mut post = [0u16; 1024];
    for a in tx.after.iter().chain([&extra]) {
        for (a, b) in post.iter_mut().zip(xof(&a.image(), &mut vec![])) {
            *a = a.wrapping_add(b);
        }
    }
    let mut raw = b"SBNK\x01\0\0\0".to_vec();
    raw.extend(1u64.to_le_bytes());
    raw.extend([0; 16]);
    raw.extend(context.parent);
    raw.extend(context.poh);
    raw.extend(tx.bank_hash);
    raw.extend(context.signatures.to_le_bytes());
    raw.extend(lattice_bytes(&pre));
    raw.extend(lattice_bytes(&post));
    raw.extend(3u64.to_le_bytes());
    for (old, now) in [
        (None, &extra),
        (Some(&accounts[1]), &tx.after[1]),
        (Some(&accounts[0]), &tx.after[0]),
    ] {
        raw.extend(now.key);
        for a in [old, Some(now)] {
            raw.push(a.is_some() as u8);
            if let Some(a) = a {
                raw.extend(a.lamports.to_le_bytes());
                raw.extend(a.owner);
                raw.push(0);
                raw.extend((a.data.len() as u64).to_le_bytes());
                raw.extend(&a.data);
            }
        }
    }
    let replay = |amount: u64| -> Result<Witness> {
        let mut w = Witness::new("journal", &[]);
        let mut t = FullTrace::parse(&serde_json::to_vec(
            &serde_json::json!({"source":2,"destination":1,"amount":amount}),
        )?)?;
        bank(&raw, 1, tx.bank_hash, Some(&mut w), &mut t)?;
        t.attach(w, tx.bank_hash)
    };
    assert!(replay(258).is_err());
    let w = replay(257)?;
    check(&w);
    let proof = prove(&w)?;
    let id = index(&w, "bank_xof");
    // Recompute a complete, locally valid leaf on a changed account byte.
    // The next compression must consume its actual chaining value.
    reject(
        &w,
        &proof,
        id,
        Flip {
            input: &*w.streams[id],
            hints: vec![256 + 64],
            public: None,
            row: 0,
        },
        None,
        true,
    );
    let id = index(&w, "lt_hash_delta");
    // Shift old and next together on the first access. The signed delta
    // still holds, but the initial zero pin must reject it.
    let row = crate::tests::check_row(&w, id, 0);
    let next = journal::NEXT as usize;
    let bit = (0..512).find(|&i| !row[next + i]).unwrap();
    reject(
        &w,
        &proof,
        id,
        Flip {
            input: &*w.streams[id],
            hints: vec![bit, next - 2 + bit],
            public: None,
            row: 0,
        },
        None,
        true,
    );
    assert!(VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
    Ok(())
}
#[test]
fn sbpf_vm_bank() -> Result<()> {
    use sha2::{Digest as _, Sha256};
    for token in [true, false] {
        let (accounts, bank) = example(token);
        let tx = transfer(accounts, 257, &bank, None)?;
        let balance = |a: &Account| {
            if token {
                word_at(&a.data, 64)
            } else {
                a.lamports
            }
        };
        assert_eq!(
            tx.after.each_ref().map(balance),
            if token {
                [4_294_967_043, 512]
            } else {
                [8_999_743, 2_100_257]
            }
        );
        let mut state = [0u16; 1024];
        for a in &tx.after {
            let mut x = [0; 2048];
            blake3::Hasher::new()
                .update(&a.image())
                .finalize_xof()
                .fill(&mut x);
            for (i, b) in x.chunks_exact(2).enumerate() {
                state[i] = state[i].wrapping_add(u16::from_le_bytes(b.try_into()?));
            }
        }
        let h = Sha256::new()
            .chain_update(bank.parent)
            .chain_update(bank.signatures.to_le_bytes())
            .chain_update(bank.poh)
            .finalize();
        let expected: Digest = Sha256::new()
            .chain_update(h)
            .chain_update(lattice_bytes(&state))
            .finalize()
            .into();
        assert_eq!(tx.bank_hash, expected);
        let w = tx.witness;
        check(&w);
        let proof = prove(&w)?;
        assert!(VerifierKey::from_srel(w.srel.clone()).verify(&w.statement, &proof));
        let id = index(&w, "sbpf_accounts");
        let byte = if token { 238 + 8 + 160 } else { 73 };
        // The public postimage itself feeds the transfer equations.
        reject(
            &w,
            &proof,
            id,
            Flip {
                input: &*w.streams[id],
                hints: vec![],
                public: Some(byte * 8),
                row: 0,
            },
            Some(64 + byte * 8),
            false,
        );
        if token {
            // Recompute the *entire* BLAKE3 compression on an
            // unauthenticated byte of the postimage. Local hash
            // constraints hold. Its input edge to RAM must fail.
            let hash = index(&w, "blake3_xof");
            reject(
                &w,
                &proof,
                hash,
                Flip {
                    input: &*w.streams[hash],
                    hints: vec![256 + 64],
                    public: None,
                    row: 35,
                },
                None,
                true,
            );
        }
    }
    Ok(())
}
#[test]
fn sbpf_vm_alu() -> Result<()> {
    let w = arithmetic()?;
    check(&w);
    assert_eq!(&w.statement[..8], &65792u64.to_le_bytes());
    let proof = prove(&w)?;
    let s = SrelBundle::decode(&w.srel.encode()).unwrap();
    assert_eq!(s, w.srel);
    assert!(spliff_verify::VerifierKey::from_srel(s).verify(&w.statement, &proof));
    Ok(())
}
#[test]
fn fused_add_and_parity_keep_only_live_bytes() -> Result<()> {
    let text = assemble(&[
        (0xb7, 0, 0, 0, -1),
        (0xb7, 2, 0, 0, 7),
        (0xb7, 3, 0, 0, 11),
        (0xb7, 4, 0, 0, 23),
        (0x0c, 0, 2, 0, 0),
        (0x0c, 0, 3, 0, 0),
        (0x0c, 0, 4, 0, 0),
        (0xac, 0, 2, 0, 0),
        (0xac, 0, 3, 0, 0),
        (0x54, 0, 0, 0, 255),
        (0x95, 0, 0, 0, 0),
    ]);
    let w = execute(&text, Version::V3, 11)?;
    assert_eq!(word_at(&w.statement, 0), 40 ^ 7 ^ 11);
    let id = index(&w, "sbpf_ssa");
    let t = &w.srel.tables[id];
    // Two constants, 16 PC/time hints, four live bytes, one 8+2 bit
    // sum and eight two-bit populations for three-way XOR.
    assert_eq!(
        (t.num_hints, t.num_wires, t.constraints.len()),
        (48, 76, 10)
    );
    assert!(t.constraints.iter().all(SparseRow::is_linear));
    assert!(!t
        .forward_schedule
        .iter()
        .any(|op| matches!(op, BitSliceOp::And { .. })));
    let mut row = crate::tests::check_row(&w, id, 0);
    for bit in 50..76 {
        row[bit] ^= true;
        assert!(!t.check_assignment(&row), "wire {bit}");
        row[bit] ^= true;
    }
    let proof = prove(&w)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    assert!(vk.verify(&w.statement, &proof));
    let mut claim = w.statement.clone();
    for bit in 0..25 {
        let byte = bit % 8;
        let mask = 1 << (bit / 8);
        claim[byte] ^= mask;
        assert!(!vk.verify(&claim, &proof));
        claim[byte] ^= mask;
    }
    Ok(())
}

#[test]
fn repeated_block_binds_the_overwritten_shift_count() -> Result<()> {
    let text = assemble(&[
        (0xb7, 0, 0, 0, 1),
        (0xb7, 2, 0, 0, 2),
        (0xb7, 3, 0, 0, 3),
        (0x04, 2, 0, 0, 1), // r2 = 3
        (0x6c, 0, 2, 0, 0), // r0 <<= r2 & 31
        (0xb7, 2, 0, 0, 2), // overwrite the count
        (0x17, 3, 0, 0, 1),
        (0x55, 3, 0, -5, 0),
        (0x95, 0, 0, 0, 0),
    ]);
    let w = execute(&text, Version::V3, 19)?;
    assert_eq!(word_at(&w.statement, 0), 512);
    check(&w);
    let id = index(&w, "sbpf_ssa");
    assert_eq!(w.streams[id].total_rows(), 3);
    let proof = prove(&w)?;
    assert!(VerifierKey::from_srel(w.srel.clone()).verify(&w.statement, &proof));
    // 8 PC bits, 10 cycle bits, 29 surviving r0 bits, then low r2.
    let mut h = vec![0; w.srel.tables[id].num_hints as usize];
    w.streams[id].fill_batch(1, 1, &mut [], &mut h);
    let mut hints: Vec<_> = h.into_iter().map(|b| b != 0).collect();
    for j in 47..52 {
        hints[j] ^= true;
        assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&[], &hints));
        hints[j] ^= true;
    }
    let bad = assemble(&[(0x64, 0, 0, 0, 32), (0x95, 0, 0, 0, 0)]);
    assert!(execute(&bad, Version::V3, 2).is_err());
    Ok(())
}

#[test]
fn sbpf_vm_shift_memory() -> Result<()> {
    let text = assemble(&[
        (0x18, 0, 0, 0, 0x67891234),
        (0, 0, 0, 0, 0x87654321u32 as i32),
        (0x7b, 10, 0, -9, 0),
        (0x79, 2, 10, -9, 0),
        (0x67, 0, 0, 0, 13),
        (0x7f, 0, 2, 0, 0),
        (0xcf, 2, 0, 0, 0),
        (0xaf, 0, 2, 0, 0),
        (0x47, 0, 0, 0, 0x22),
        (0x57, 0, 0, 0, -2),
        (0xdc, 0, 0, 0, 64),
        (0x95, 0, 0, 0, 0),
    ]);
    let w = execute(&text, Version::V3, 16)?;
    let x = 0x8765432167891234u64;
    let y = (x << 13) >> (x & 63);
    let z = ((y ^ ((x as i64 >> (y & 63)) as u64)) | 0x22) & !1;
    assert_eq!(w.statement[..8], z.swap_bytes().to_le_bytes());
    check(&w);
    let proof = prove(&w)?;
    assert!(spliff_verify::VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
    Ok(())
}

#[test]
fn sbpf_vm_program_guards() -> Result<()> {
    let (accounts, bank) = example(false);
    let exit = assemble(&[(0x95, 0, 0, 0, 0)]);
    assert!(transfer(accounts.clone(), 1, &bank, Some(&exit)).is_err());
    assert!(transfer(accounts.clone(), accounts[0].lamports + 1, &bank, None).is_err());
    let debit_all = transfer(accounts.clone(), accounts[0].lamports, &bank, None)?;
    assert_eq!(debit_all.after[0].lamports, 0);
    check(&debit_all.witness);
    let mut overflow = accounts;
    overflow[1].lamports = u64::MAX;
    assert!(transfer(overflow, 1, &bank, None).is_err());
    let (mut tokens, bank) = example(true);
    tokens[1].data[0] ^= 1;
    assert!(transfer(tokens, 1, &bank, None).is_err());
    let bad = assemble(&[
        (0x05, 0, 0, 1, 0),
        (0x18, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (0x95, 0, 0, 0, 0),
    ]);
    assert!(execute(&bad, Version::V3, 4).is_err());
    let cycle = assemble(&[(0x05, 0, 0, -1, 0)]);
    assert!(execute(&cycle, Version::V3, 2).is_err());
    Ok(())
}

#[test]
#[ignore = "requires SOLCAP_DIR with both mainnet slots"]
fn sbpf_vm_mainnet() -> Result<()> {
    let root = std::env::var_os("SOLCAP_DIR").ok_or("missing SOLCAP_DIR")?;
    let root = Path::new(&root);
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/solana");
    for slot in [482653434, 482658242] {
        let path = fixtures.join(format!("spl-{slot}.json"));
        let w = capture_transfer(root, slot, &path)?;
        let proof = prove(&w)?;
        let id = index(&w, "sbpf_bank_hash");
        let hash = &crate::tests::check_row(&w, id, 0)[578..834];
        assert!(VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
        let combined = capture(root, slot)?;
        let explicit = capture_with_trace(root, slot, Some(&path))?;
        assert_eq!(combined.statement, explicit.statement);
        assert_eq!(combined.srel.vk_digest(), explicit.srel.vk_digest());
        let block = index(&combined, "solana_block");
        let head = index(&combined, "sbpf_bank_hash");
        assert_eq!(hash, &crate::tests::check_row(&combined, block, 0)[66..322]);
        assert_eq!(hash, &crate::tests::check_row(&combined, head, 0)[578..834]);
        assert!(combined
            .srel
            .hotwire
            .as_ref()
            .unwrap()
            .bindings
            .contains(&WireLink::Copy(
                Port(head as u16, 0, 578),
                Port(block as u16, 0, 66),
                256
            )));
        let counts = combined
            .streams()
            .iter()
            .map(|s| s.total_rows() as usize)
            .collect();
        let l =
            spliff_verify::links::fold::Layout::new(&combined.srel, counts, &combined.statement)
                .ok_or("invalid composite link layout")?;
        spliff_verify::folded::FoldedLayout::new(&combined.srel, &l)
            .ok_or("invalid composite fold")?;
    }
    Ok(())
}
