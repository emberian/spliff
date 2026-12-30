use super::*;
use spliff_core::PrivacyMode;
use spliff_verify::VerifierKey;

fn table_id(w: &Witness, name: &str) -> usize {
    w.srel.tables.iter().position(|t| t.name == name).unwrap()
}

fn inputs(w: &Witness, id: usize, row: usize) -> Vec<bool> {
    let t = &w.srel.tables[id];
    assert_eq!(t.public_ties, 0);
    let mut h = vec![0; t.num_hints as usize];
    w.streams[id].fill_batch(row as u64, 1, &mut [], &mut h);
    let hints = h.into_iter().map(|x| x != 0).collect::<Vec<_>>();
    assert!(
        t.check_forward_satisfies_matrix(&[], &hints),
        "{} row {row}",
        t.name
    );
    hints
}

fn reject_bit(w: &Witness, id: usize, row: usize, bit: usize) {
    let mut h = inputs(w, id, row);
    h[bit] = !h[bit];
    let t = &w.srel.tables[id];
    assert!(
        !t.check_forward_satisfies_matrix(&[], &h),
        "{} row {row} hint {bit}",
        t.name
    );
}

#[test]
fn product_and_division_forgeries() -> Result<()> {
    for name in ["mul_chain50", "mul_chain88"] {
        let w = execute(name, 128)?;
        let id = table_id(&w, "isa_833_0");
        let t = &w.srel.tables[id];
        assert!(t.constraints.iter().all(SparseRow::is_linear));
        assert_eq!(multiply::hints(0), 457);
        let base = (t.num_hints - multiply::hints(0)) as usize;
        for bit in [0, 31, 32, 63, 64, 96, 127, 128, 136, 137, 456] {
            reject_bit(&w, id, 0, base + bit);
        }
        let div = table_id(&w, "isa_ab3_0");
        reject_bit(&w, div, 0, RESULT as usize);
        let base = (w.srel.tables[div].num_hints - multiply::hints(5)) as usize;
        reject_bit(&w, div, 0, base + 128);
    }
    Ok(())
}

#[test]
fn product_link_width_and_wire_bounds() -> Result<()> {
    let mut w = execute("mul_chain50", 128)?;
    let id = table_id(&w, "isa_833_0");
    let rows: Vec<_> = w
        .streams()
        .iter()
        .map(|s| s.total_rows() as usize)
        .collect();
    let end = w.srel.tables[id].num_wires;
    let mut accepts = |a_bits, b_bits, out| {
        let links = &mut w.srel.hotwire.as_mut().unwrap().bindings;
        links.push(WireLink::Product {
            table: id as u16,
            a: 2,
            b: 66,
            out,
            a_bits,
            b_bits,
        });
        let ok =
            spliff_verify::links::fold::Layout::new(&w.srel, rows.clone(), &w.statement).is_some();
        w.srel.hotwire.as_mut().unwrap().bindings.pop();
        ok
    };
    assert!(accepts(32, 27, end - 59));
    assert!(!accepts(32, 28, end - 60));
    assert!(!accepts(0, 24, 2));
    assert!(!accepts(32, 0, 2));
    assert!(!accepts(32, 24, end - 55));
    assert!(!accepts(32, 24, u32::MAX));
    Ok(())
}

#[test]
fn product_links_bind_the_unused_high_half() -> Result<()> {
    // MUL x1,x0,x0. Set bit 127 of the full product and the matching
    // top bit of the last partial together on the last active row.
    // This preserves every local equation and the entire public state.
    struct HighBit<'a> {
        src: &'a dyn TableInputStream,
        bits: [usize; 2],
    }
    impl TableInputStream for HighBit<'_> {
        fn total_rows(&self) -> u64 {
            self.src.total_rows()
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            self.src.fill_batch(start, n, p, h);
            if n > 0 && start + n as u64 == self.total_rows() {
                for bit in self.bits {
                    h[bit * n.div_ceil(32) + (n - 1) / 32] ^= 1 << ((n - 1) % 32);
                }
            }
        }
    }
    for n in [1, 129] {
        let mut words = vec![0x020000b3; n];
        words.push(0x73);
        let code = program(&words);
        let (m, tr, rom) = run(&code, n)?;
        let w = witness("mul", &code, m, tr, rom)?;
        let id = table_id(&w, "isa_833_0");
        let t = &w.srel.tables[id];
        let end = t.num_hints as usize;
        let changed = HighBit {
            src: w.streams[id].as_ref(),
            bits: [end - multiply::hints(0) as usize + 127, end - 1],
        };
        let mut h = vec![0; end];
        changed.fill_batch(n as u64 - 1, 1, &mut [], &mut h);
        let hints = h.iter().map(|&b| b == 1).collect::<Vec<_>>();
        assert!(t.check_forward_satisfies_matrix(&[], &hints));
        let engine = spliff_cpu::CpuEngine::scalar();
        let vk = VerifierKey::from_srel(w.srel.clone());
        let prove = |streams: &[&dyn TableInputStream]| {
            spliff_prover::try_prove_relation(
                &engine,
                &w.srel,
                &w.statement,
                streams,
                PrivacyMode::ZkConstantTime,
            )
        };
        let mut streams = w.streams();
        assert!(vk.verify(&w.statement, &prove(&streams).unwrap()));
        streams[id] = &changed;
        match prove(&streams) {
            Ok(proof) => assert!(!vk.verify(&w.statement, &proof)),
            Err(spliff_prover::ProveError::Sumcheck) => (),
            Err(e) => panic!("unexpected product error {e:?}"),
        }
    }
    Ok(())
}

#[test]
fn sha256_delta_and_untaken_branch() -> Result<()> {
    let code = image("sha256")?;
    let (_, tr, rom) = run(code, 7000)?;
    let w = execute("sha256", 7000)?;
    let first_clock = w.srel.hotwire.as_ref().unwrap().regions[0].1[0].base_wire;
    let delta = first_clock as usize - 64 - 2;
    for tag in [0x33, 0x233, 0x103] {
        // ADD, XOR, LW
        let cycle = tr
            .pc
            .iter()
            .position(|i| opcode(rom[*i as usize]) == tag)
            .unwrap();
        for bit in [0, 31, 32, 63] {
            reject_bit(&w, 0, cycle, delta + bit);
        }
        let id = table_id(&w, &format!("isa_{tag:03x}_0"));
        reject_bit(&w, id, 0, RESULT as usize);
    }
    let id = table_id(&w, "isa_0e3_0");
    let p = w.srel.shout_roms[0].log_entries as usize;
    let (row, (cycle, &ip)) = tr
        .pc
        .iter()
        .enumerate()
        .filter(|(_, i)| opcode(rom[**i as usize]) == 0xe3)
        .enumerate()
        .find(|(_, (i, ip))| tr.pc[i + 1] == **ip + 1)
        .unwrap();
    let mut h = inputs(&w, id, row);
    let target = ip as i64 + (rom[ip as usize].imm as i64) / 4;
    assert_ne!(i64::from(tr.pc[cycle + 1]), target);
    for bit in 0..p {
        h[PC as usize + p + bit] = target >> bit & 1 != 0;
    }
    assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&[], &h));
    Ok(())
}

#[test]
fn pointer_chase_address_and_store() -> Result<()> {
    let w = execute("ram_pointer_chase", 83_000)?;
    let id = table_id(&w, "ram");
    // Change a valid radix-four digit, keeping its one-hot constraint.
    let mut h = inputs(&w, id, 0);
    h[..4].rotate_left(1);
    assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&[], &h));
    reject_bit(&w, id, 0, 28);
    for (name, field) in [("isa_1a3_0", 64), ("isa_183_0", 128)] {
        let id = table_id(&w, name);
        let base = w.srel.tables[id].num_hints as usize - 192 - 17;
        reject_bit(&w, id, 0, base + field);
    }
    Ok(())
}

// Change the supplied public words as well as the statement. A plain
// transcript mutation alone would not test the link to the last Twist read.
struct Changed<'a> {
    src: &'a dyn TableInputStream,
    bit: usize,
}
impl TableInputStream for Changed<'_> {
    fn total_rows(&self) -> u64 {
        self.src.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        self.src.fill_batch(start, n, p, h);
        if start == 0 && n > 0 {
            p[self.bit / 32] ^= 1 << (self.bit % 32);
        }
    }
}
fn check_public(w: &Witness, bytes: &[usize], reprove: &[usize]) {
    let engine = spliff_cpu::CpuEngine::scalar();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let prove = |p: &[u8], s: &[&dyn TableInputStream]| {
        spliff_prover::try_prove_relation(&engine, &w.srel, p, s, PrivacyMode::ZkConstantTime)
    };
    let proof = prove(&w.statement, &w.streams()).unwrap();
    assert!(vk.verify(&w.statement, &proof));
    for &byte in bytes {
        let mut public = w.statement.clone();
        public[byte] ^= 1;
        assert!(!vk.verify(&public, &proof));
        if reprove.contains(&byte) {
            let mut streams = w.streams();
            let changed = Changed {
                src: *streams.last().unwrap(),
                bit: 8 * byte,
            };
            *streams.last_mut().unwrap() = &changed;
            use spliff_prover::ProveError;
            match prove(&public, &streams) {
                Ok(other) => assert!(!vk.verify(&public, &other), "forged public byte {byte}"),
                Err(ProveError::InvalidRow | ProveError::Sumcheck) => (),
                Err(e) => panic!("unexpected proving error for public byte {byte}: {e:?}"),
            }
        }
    }
}

#[test]
fn final_ram_and_registers() -> Result<()> {
    let w = execute("sha256", 7000)?;
    assert_eq!(
        &w.statement[296..304],
        &0x8f01cfea_ba7816bfu64.to_le_bytes()
    );
    check_public(&w, &[0, 32, 40, 120, 296, 327], &[296]);
    // Short image writes a nonzero result to the output region. Re-prove
    // each wrong claim against the same key and modified public input.
    let code = program(&[0x00300537, 0x01700593, 0x00b53023, 0x73]);
    let (m, t, rom) = run(&code, 3)?;
    let w = witness("store", &code, m, t, rom)?;
    assert_eq!(w.statement[296], 23);
    check_public(&w, &[128, 296, 327], &[128, 296, 327]);
    Ok(())
}

#[test]
fn rollup_output_word() -> Result<()> {
    let w = rollup::execute(rollup::Chain::example(1)?)?.witness;
    let t = &w.srel.tables[0];
    let mut p = vec![0; 25];
    let mut h = vec![0; t.num_hints as usize];
    w.streams[0].fill_batch(0, 1, &mut p, &mut h);
    let hints = h.into_iter().map(|b| b == 1).collect::<Vec<_>>();
    let mut public = (0..800)
        .map(|i| p[i / 32] >> (i % 32) & 1 != 0)
        .collect::<Vec<_>>();
    assert!(t.check_forward_satisfies_matrix(&public, &hints));
    public[256] ^= true;
    assert!(!t.check_forward_satisfies_matrix(&public, &hints));
    Ok(())
}

fn program(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn all_m_encodings_and_exceptions() -> Result<()> {
    // Test the independent interpreter and the two halves of the arithmetic
    // relation on boundary values, including arbitrary high halves on W ops.
    let layout = Layout {
        pc_bits: 3,
        time: 1,
        rd_bits: 5,
        delta_base: 0,
        edge: None,
    };
    for word in [false, true] {
        for f in 0..8 {
            if word && matches!(f, 1..=3) {
                continue;
            }
            let tag = (if word { 0x3b } else { 0x33 }) | (f << 7) | 2048;
            let mut bindings = Vec::new();
            let t = kernel::circuit(layout, tag, 0, 0, &mut bindings);
            assert_eq!(bindings.len(), 6);
            for (x, y) in [
                (0, 0),
                (123, 0),
                (!0, 0),
                (!0, !0),
                (1 << 63, !0),
                (1 << 63, 1),
                (1 << 31, !0),
                (0xaaaa_aaaa_8000_0000, 0x1234_5678_ffff_ffff),
                (u64::MAX - 1, 3),
                (77, (-3i64) as u64),
                ((-77i64) as u64, (-3i64) as u64),
                (u64::MAX, 1 << 63),
                (0x8000_0000_0000_0001, 0xdead_beef_cafe_babe),
            ] {
                let product = multiply::Product::new(x, y, f, word);
                let z = muldiv(x, y, f, word).0;
                let z = if word { z as i32 as u64 } else { z };
                let mut h = vec![false; t.num_hints as usize];
                let mut put = |off: u32, v: u64, len: u32| {
                    for i in 0..len {
                        h[(off + i) as usize] = v >> i & 1 != 0;
                    }
                };
                put(0, tag.into(), 12);
                put(RS1 + 6, x, 64);
                put(RS2 + 6, y, 64);
                put(RESULT, z, 64);
                put(layout.next(), 1, 3);
                let mut pos = layout.size();
                product.write(f, |v, n| {
                    put(pos, v, n as u32);
                    pos += n as u32;
                });
                assert_eq!(pos, t.num_hints);
                let row = t.checked_row(&[], &h).unwrap();
                let read = |base: u32, width: u8| {
                    (0..width).fold(0u64, |acc, j| {
                        acc | (u64::from(row[base as usize + j as usize]) << j)
                    })
                };
                for &link in &bindings {
                    let WireLink::Product {
                        table: 0,
                        a,
                        b,
                        out,
                        a_bits,
                        b_bits,
                    } = link
                    else {
                        panic!("unexpected binding {link:?}");
                    };
                    assert_eq!(
                        read(a, a_bits) * read(b, b_bits),
                        read(out, a_bits + b_bits)
                    );
                }
                h[RESULT as usize] ^= true;
                assert!(!t.check_forward_satisfies_matrix(&[], &h));
            }
        }
    }
    Ok(())
}

#[test]
fn signed_branch_jumps_and_subword_memory() -> Result<()> {
    let mut words = vec![
        0xfff00093, // x1 = -1
        0x00100113, // x2 = 1
        0x00300537, // x10 = output
    ];
    // Each branch skips one NOP when taken. Swap operands to exercise
    // both signed orderings and the opposite unsigned ordering.
    let mut n = words.len();
    for f in [0, 1, 4, 5, 6, 7] {
        for (a, b, take) in [
            (2, 1, matches!(f, 1 | 5 | 6)),
            (1, 2, matches!(f, 1 | 4 | 7)),
            (1, 1, matches!(f, 0 | 5 | 7)),
        ] {
            words.extend([b << 20 | a << 15 | f << 12 | 0x463, 0x13]);
            n += if take { 1 } else { 2 };
        }
    }
    words.extend([
        0x008002ef, 0x13, // JAL +8
        0x00000297, 0x00d282e7, 0x13,       // AUIPC then odd JALR skips the NOP
        0x00100033, // write to x0
        0x401101b3, // x3 = x2 - x1
        0x401101bb, // SUBW
        0x0010a233, 0x0020b233, // SLT, SLTU
        0x0000a213, 0xfff13213, // SLTI, SLTIU
    ]);
    n += 10;
    // SD then narrower overlapping stores to nonzero lanes.
    for (f, offset, src) in [(3, 0, 1), (2, 4, 2), (1, 2, 2), (0, 1, 2)] {
        words.push(src << 20 | 10 << 15 | f << 12 | offset << 7 | 0x23);
        n += 1;
    }
    for f in 0..7 {
        words.push(10 << 15 | f << 12 | (11 + f) << 7 | 3);
        n += 1;
    }
    words.push(0x73);
    let code = program(&words);
    let (m, t, rom) = run(&code, n)?;
    assert_eq!(m.pc, START + code.len() as u64 - 4);
    assert_eq!(m.regs[0], 0);
    assert_eq!(m.regs[3], 2);
    assert_eq!(m.regs[11], !0);
    assert_eq!(m.regs[15], 255);
    assert_eq!(m.ram[&0x300000], 0x0000_0001_0001_01ff);
    let w = witness("control", &code, m, t, rom)?;
    let id = table_id(&w, "isa_263_0");
    let p = w.srel.shout_roms[0].log_entries as usize;
    let mut h = inputs(&w, id, 0);
    let field = PC as usize + p;
    let next = (0..p).fold(0usize, |v, k| v | ((h[field + k] as usize) << k));
    for bit in 0..p {
        h[field + bit] = (next + 1) >> bit & 1 != 0;
    }
    assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&[], &h));
    check_public(&w, &[40, 296], &[]);
    Ok(())
}

#[test]
fn shift_counts_and_m_routing() -> Result<()> {
    let mut words = vec![0x89abc0b7, 0xdef08093];
    for op in [0x33, 0x3b] {
        for shift in 0..64 {
            words.push(shift << 20 | 0x113);
            for (top, f) in [(0, 1), (0, 5), (32, 5)] {
                words.push(top << 25 | 2 << 20 | 1 << 15 | f << 12 | 3 << 7 | op);
            }
        }
        for rhs in [0, 3, 0xfff] {
            words.push(rhs << 20 | 0x113);
            for f in 0..8 {
                if op == 0x3b && matches!(f, 1..=3) {
                    continue;
                }
                words.push(1 << 25 | 2 << 20 | 1 << 15 | f << 12 | 3 << 7 | op);
            }
        }
    }
    let n = words.len();
    words.push(0x73);
    let code = program(&words);
    let (m, t, rom) = run(&code, n)?;
    let w = witness("shifts", &code, m, t, rom)?;
    check_public(&w, &[64], &[]);
    Ok(())
}

#[test]
fn noncanonical_division_witnesses() {
    let layout = Layout {
        pc_bits: 3,
        time: 1,
        rd_bits: 5,
        delta_base: 0,
        edge: None,
    };
    // Supply both halves of an internally consistent product and adjust
    // the result too. Only the strict bound and zero rule distinguish them.
    for f in [4, 5, 6, 7] {
        let tag = 0x833 | (f << 7);
        let t = kernel::circuit(layout, tag, 0, 0, &mut Vec::new());
        for (d, q, r, valid) in [
            (3u64, 3u64, 1u64, true),
            (3, 2, 4, false),
            (0, !0, 10, true),
            (0, 0, 10, false),
        ] {
            assert_eq!(d * q + r, 10);
            let mut h = vec![false; t.num_hints as usize];
            let mut put = |base: u32, x: u64, n: u32| {
                for b in 0..n {
                    h[(base + b) as usize] = x >> b & 1 == 1;
                }
            };
            put(0, tag.into(), 12);
            put(RS1 + 6, 10, 64);
            put(RS2 + 6, d, 64);
            put(RESULT, if f < 6 { q } else { r }, 64);
            put(layout.next(), 1, 3);
            let mut pos = layout.size();
            multiply::Product { a: q, b: d, rem: r }.write(f, |v, n| {
                put(pos, v, n as u32);
                pos += n as u32;
            });
            assert_eq!(t.check_forward_satisfies_matrix(&[], &h), valid);
        }
    }
}
