use super::*;
use spliff_core::{srel::RowKind, PrivacyMode};
use spliff_prover::ProveError;
use spliff_verify::VerifierKey;

fn table_id(w: &Witness, name: &str) -> usize {
    w.srel
        .tables
        .iter()
        .position(|t| t.name == name)
        .unwrap_or_else(|| panic!("no table {name}"))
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

fn products_valid(links: &[WireLink], id: usize, row: &[bool]) -> bool {
    let read = |base: u32, width: u8| {
        (0..width).fold(0u64, |acc, j| {
            acc | (u64::from(row[base as usize + j as usize]) << j)
        })
    };
    links.iter().all(|&link| match link {
        WireLink::Product {
            table,
            a,
            b,
            out,
            a_bits,
            b_bits,
        } if table as usize == id => {
            read(a, a_bits) * read(b, b_bits) == read(out, a_bits + b_bits)
        }
        _ => true,
    })
}

fn reject_bit(w: &Witness, id: usize, row: usize, bit: usize) {
    let mut h = inputs(w, id, row);
    let t = &w.srel.tables[id];
    let valid = |h: &[bool]| {
        t.checked_row(&[], h)
            .is_some_and(|r| products_valid(&w.srel.hotwire.as_ref().unwrap().bindings, id, &r))
    };
    assert!(valid(&h));
    h[bit] = !h[bit];
    assert!(!valid(&h), "{} row {row} hint {bit}", t.name);
}

/// Indices of the constraints that a row violates. The schedule fixes
/// every wire that is not an input, so a row is named by its inputs.
fn violated(t: &TableSpec, public: &[bool], hints: &[bool]) -> Vec<usize> {
    let mut probe = t.clone();
    probe.constraints.clear();
    let wires = probe
        .checked_row(public, hints)
        .unwrap_or_else(|| panic!("{}: one-hot digits", t.name));
    probe.onehot_chunks.clear();
    (0..t.constraints.len())
        .filter(|&i| {
            probe.constraints = vec![t.constraints[i].clone()];
            !probe.check_assignment(&wires)
        })
        .collect()
}

/// Every (table, row, violated constraints) of a complete witness.
fn local_violations(
    w: &Witness,
    streams: &[&dyn TableInputStream],
) -> Vec<(String, u64, Vec<usize>)> {
    let mut found = vec![];
    for (t, s) in w.srel.tables.iter().zip(streams) {
        let words = t.public_ties.div_ceil(32) as usize;
        for row in 0..s.total_rows() {
            let mut p = vec![0; words];
            let mut h = vec![0; t.num_hints as usize];
            s.fill_batch(row, 1, &mut p, &mut h);
            let public: Vec<_> = (0..t.public_ties as usize)
                .map(|i| p[i / 32] >> (i % 32) & 1 != 0)
                .collect();
            let hints: Vec<_> = h.iter().map(|&x| x & 1 != 0).collect();
            if !t.check_forward_satisfies_matrix(&public, &hints) {
                found.push((t.name.clone(), row, violated(t, &public, &hints)));
            }
        }
    }
    found
}

fn locally_valid(w: &Witness, streams: &[&dyn TableInputStream]) {
    let found = local_violations(w, streams);
    assert!(found.is_empty(), "{found:?}");
}

/// Replace input bits of one row and leave the rest of the stream alone.
struct Patched<'a> {
    src: &'a dyn TableInputStream,
    row: u64,
    /// Public bits to flip.
    public: Vec<usize>,
    /// Hint bits to set.
    hints: Vec<(usize, bool)>,
}
impl<'a> Patched<'a> {
    fn hints(src: &'a dyn TableInputStream, row: u64, first: usize, bits: &[bool]) -> Self {
        Self {
            src,
            row,
            public: vec![],
            hints: bits
                .iter()
                .enumerate()
                .map(|(i, &b)| (first + i, b))
                .collect(),
        }
    }
}
impl TableInputStream for Patched<'_> {
    fn total_rows(&self) -> u64 {
        self.src.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        self.src.fill_batch(start, n, p, h);
        if !(start..start + n as u64).contains(&self.row) {
            return;
        }
        let lane = (self.row - start) as usize;
        let pitch = n.div_ceil(32);
        for &(bit, value) in &self.hints {
            let word = &mut h[bit * pitch + lane / 32];
            *word = *word & !(1 << (lane % 32)) | u32::from(value) << (lane % 32);
        }
        if !self.public.is_empty() {
            let width = p.len() / n;
            for &bit in &self.public {
                p[lane * width + bit / 32] ^= 1 << (bit % 32);
            }
        }
    }
}

fn prove(
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
) -> std::result::Result<Vec<u8>, ProveError> {
    spliff_prover::try_prove_relation(
        &spliff_cpu::CpuEngine::scalar(),
        srel,
        statement,
        streams,
        PrivacyMode::ZkConstantTime,
    )
}

/// The key a verifier derives by running the program again.
fn key(name: &str, code: &[u8], n: usize) -> VerifierKey {
    VerifierKey::from_srel(build(name, code, n).unwrap().srel)
}

/// Prove an honest execution and verify it under the re-executed key.
fn accepted(name: &str, code: &[u8], n: usize) -> (Witness, VerifierKey, Vec<u8>) {
    let w = build(name, code, n).unwrap();
    let proof = prove(&w.srel, &w.statement, &w.streams()).unwrap();
    let vk = key(name, code, n);
    assert!(vk.verify(&w.statement, &proof), "{name}");
    (w, vk, proof)
}

/// The relation without one of its checks. A forged witness that this
/// relation accepts and the full one refuses is refused by that check.
fn without_link(srel: &SrelBundle, index: usize) -> SrelBundle {
    let mut s = srel.clone();
    s.hotwire.as_mut().unwrap().bindings.remove(index);
    s
}
fn without_rows(srel: &SrelBundle, table: usize, rows: &[usize]) -> SrelBundle {
    let mut s = srel.clone();
    let mut i = 0;
    s.tables[table].constraints.retain(|_| {
        i += 1;
        !rows.contains(&(i - 1))
    });
    s
}
fn accepts(srel: SrelBundle, statement: &[u8], streams: &[&dyn TableInputStream]) -> bool {
    let proof = prove(&srel, statement, streams).unwrap();
    VerifierKey::from_srel(srel).verify(statement, &proof)
}

/// Execute `code` so that the instruction under test retires last, then
/// substitute `result` for the value it wrote. The final machine state,
/// the trace, the statement, the register table and every fixed link
/// agree with the substituted value. Only the kernel row of that last
/// retirement still carries the auxiliary inputs of the true result.
fn substituted(name: &str, code: &[u8], n: usize, result: u64) -> Result<Witness> {
    let (mut m, mut t, rom) = run(code, n)?;
    let d = rom[*t.pc.last().unwrap() as usize];
    assert_ne!(d.rd, 0);
    let last = t.operands.last_mut().unwrap();
    last[3] = result;
    m.regs[d.rd] = result;
    witness(name, code, m, t, rom)
}

/// High half, carries and tiles in the order of the kernel inputs,
/// recomputed from the six tiles alone.
fn product_inputs(tiles: &[u64]) -> Vec<bool> {
    let mut sums = [0u64; 4];
    for (tile, &value) in multiply::tiles().zip(tiles) {
        assert_eq!(value >> tile.width(), 0);
        for bit in 0..tile.width() {
            let k = tile.a + tile.b + bit;
            sums[(k / 32) as usize] += (value >> bit & 1) << (k % 32);
        }
    }
    let mut out = vec![];
    let mut put = |value: u64, n: u32| out.extend((0..n).map(|i| value >> i & 1 != 0));
    let mut carry = 0;
    let mut carries = 0;
    for (limb, sum) in sums.into_iter().enumerate() {
        let total = sum + carry;
        if limb >= 2 {
            put(total & 0xffff_ffff, 32);
        }
        carry = total >> 32;
        if limb < 3 {
            assert!(carry < 8);
            carries |= carry << (3 * limb);
        }
    }
    assert_eq!(carry, 0);
    put(carries, 9);
    for (tile, &value) in multiply::tiles().zip(tiles) {
        put(value, tile.width());
    }
    assert_eq!(out.len() as u32, multiply::hints(0, false));
    out
}

fn last_cycle(code: &[u8], n: usize, tag: u32) -> Result<(usize, [u64; 4])> {
    let (_, t, rom) = run(code, n)?;
    let cycle =
        t.pc.iter()
            .rposition(|&i| opcode(rom[i as usize]) == tag)
            .unwrap();
    Ok((cycle, t.operands[cycle]))
}

#[test]
fn product_and_division_forgeries() -> Result<()> {
    for name in ["mul_chain50", "mul_chain88"] {
        let w = execute(name, 128)?;
        let id = table_id(&w, "isa_833_0");
        let t = &w.srel.tables[id];
        assert!(t.constraints.iter().all(SparseRow::is_linear));
        assert_eq!(multiply::hints(0, false), 393);
        let base = (t.num_hints - multiply::hints(0, false)) as usize;
        for bit in [0, 31, 32, 63, 64, 72, 73, 96, 127, 128, 392] {
            reject_bit(&w, id, 0, base + bit);
        }
        let div = table_id(&w, "isa_ab3_0");
        reject_bit(&w, div, 0, RESULT as usize);
        let base = (w.srel.tables[div].num_hints - multiply::hints(5, false)) as usize;
        reject_bit(&w, div, 0, base);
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
    for n in [1, 129] {
        let mut words = vec![0x020000b3; n];
        words.push(0x73);
        let code = program(&words);
        let w = build("mul", &code, n)?;
        let id = table_id(&w, "isa_833_0");
        let end = w.srel.tables[id].num_hints as usize;
        let changed = Patched {
            src: w.streams[id].as_ref(),
            row: n as u64 - 1,
            public: vec![],
            hints: vec![
                (end - multiply::hints(0, false) as usize + 63, true),
                (end - 1, true),
            ],
        };
        let vk = key("mul", &code, n);
        let mut streams = w.streams();
        assert!(vk.verify(
            &w.statement,
            &prove(&w.srel, &w.statement, &streams).unwrap()
        ));
        streams[id] = &changed;
        locally_valid(&w, &streams);
        // The prover runs the verifier's link protocol over its own
        // messages. The sumcheck does not add up to its claim, so no
        // receipt exists for a verifier to read.
        match prove(&w.srel, &w.statement, &streams) {
            Err(ProveError::Sumcheck) => (),
            other => panic!("high product bit: {other:?}"),
        }
    }
    Ok(())
}

// A MUL whose stored product, carries, tiles and result all describe
// a*b + 2^32. Bit 32 of the first tile carries the lie. Every equation of
// every row holds, and so does every copy, ROM and memory link, because
// the rest of the execution uses the forged value. The six product links
// of the kernel are the only statement about a*b itself.
#[test]
fn forged_product_is_refused_by_its_product_link() -> Result<()> {
    let code = image("mul_chain50")?;
    let (cycle, [x, y, _, z]) = last_cycle(code, 128, 0x833)?;
    assert_eq!(z, x.wrapping_mul(y));
    let w = substituted("mul_chain50", code, cycle + 1, z.wrapping_add(1 << 32))?;
    let id = table_id(&w, "isa_833_0");
    let table = &w.srel.tables[id];
    let honest = multiply::Product::new(x, y, 0, false);
    let mut tiles: Vec<u64> = multiply::tiles().map(|t| t.product(honest)).collect();
    tiles[0] += 1 << 32;
    let forged = product_inputs(&tiles);
    let first = (table.num_hints - multiply::hints(0, false)) as usize;
    let row = w.streams[id].total_rows() - 1;
    let kernel = Patched::hints(w.streams[id].as_ref(), row, first, &forged);
    let mut streams = w.streams();
    streams[id] = &kernel;
    locally_valid(&w, &streams);

    let links = &w.srel.hotwire.as_ref().unwrap().bindings;
    let products: Vec<usize> = (0..links.len())
        .filter(|&i| matches!(links[i], WireLink::Product { table, .. } if table == id as u16))
        .collect();
    assert_eq!(products.len(), 6);
    // Refused inside the link argument: the prover runs the verifier's
    // protocol over its own messages and the sumcheck does not sum to
    // its claim. The local row check has nothing to object to.
    match prove(&w.srel, &w.statement, &streams) {
        Err(ProveError::Sumcheck) => (),
        other => panic!("forged product: {other:?}"),
    }
    // Without the link of the first tile the same witness is proved and
    // verified. Without the link of any other tile it is still refused.
    assert!(accepts(
        without_link(&w.srel, products[0]),
        &w.statement,
        &streams
    ));
    for &other in &products[1..] {
        match prove(&without_link(&w.srel, other), &w.statement, &streams) {
            Err(ProveError::Sumcheck) => (),
            other => panic!("forged product: {other:?}"),
        }
    }
    Ok(())
}

// DIVU with (q, r) replaced by (q - 1, r + b). The product q*b, its
// links, the sum q*b + r = x and the result all agree with the smaller
// quotient. Only the strict bound r < b is false.
#[test]
fn noncanonical_remainder_is_refused_by_the_strict_bound_row() -> Result<()> {
    let code = image("mul_chain50")?;
    let (cycle, [x, b, _, q]) = last_cycle(code, 128, 0xab3)?;
    let r = x % b;
    assert!(q == x / b && q > 0 && r.checked_add(b).is_some());
    let w = substituted("mul_chain50", code, cycle + 1, q - 1)?;
    let id = table_id(&w, "isa_ab3_0");
    let table = &w.srel.tables[id];
    let mut forged = vec![];
    multiply::Product {
        a: q - 1,
        b,
        rem: r + b,
    }
    .write(5, false, |v, n| {
        forged.extend((0..n).map(|i| v >> i & 1 != 0))
    });
    let first = (table.num_hints - multiply::hints(5, false)) as usize;
    let row = w.streams[id].total_rows() - 1;
    let kernel = Patched::hints(w.streams[id].as_ref(), row, first, &forged);
    let mut streams = w.streams();
    streams[id] = &kernel;

    // Exactly one equation of one row fails: less + div_zero = 1, where
    // div_zero selects the all-ones quotient when b = 0.
    let found = local_violations(&w, &streams);
    let [(name, at, rows)] = &found[..] else {
        panic!("{found:?}");
    };
    assert_eq!((name.as_str(), *at, rows.len()), ("isa_ab3_0", row, 1));
    let bound = &table.constraints[rows[0]];
    let terms: Vec<_> = bound.coefficients().collect();
    assert_eq!(bound.kind(), RowKind::Linear);
    let [(_, 1), (div_zero, 1), (1, -1)] = terms[..] else {
        panic!("{terms:?}");
    };
    assert!(table
        .constraints
        .iter()
        .any(|c| c.kind() == RowKind::Linear && c.coefficients().any(|v| v == (div_zero, -64))));

    // The prover evaluates the row before it commits to anything.
    match prove(&w.srel, &w.statement, &streams) {
        Err(ProveError::InvalidRow) => (),
        other => panic!("noncanonical remainder: {other:?}"),
    }
    assert!(accepts(
        without_rows(&w.srel, id, rows),
        &w.statement,
        &streams
    ));
    Ok(())
}

// DIVU by zero must return all ones. Clear quotient bits and keep
// q*0 + r = x, the product links and the result consistent.
#[test]
fn zero_divisor_quotient_is_refused_by_the_count_row() -> Result<()> {
    // x1 = 10 ; x3 = x1 / x0 (unsigned)
    let code = program(&[0x00a00093, 0x0200d1b3, 0x73]);
    let (_, [x, b, _, q]) = last_cycle(&code, 2, 0xab3)?;
    assert_eq!((x, b, q), (10, 0, !0));
    for quotient in [!0 ^ (1 << 7), 0] {
        let w = substituted("divide", &code, 2, quotient)?;
        let id = table_id(&w, "isa_ab3_0");
        let table = &w.srel.tables[id];
        let mut forged = vec![];
        multiply::Product {
            a: quotient,
            b: 0,
            rem: x,
        }
        .write(5, false, |v, n| {
            forged.extend((0..n).map(|i| v >> i & 1 != 0))
        });
        let first = (table.num_hints - multiply::hints(5, false)) as usize;
        let kernel = Patched::hints(w.streams[id].as_ref(), 0, first, &forged);
        let mut streams = w.streams();
        streams[id] = &kernel;

        // The count cannot reach 64 with even one quotient bit clear.
        let found = local_violations(&w, &streams);
        let [(name, 0, rows)] = &found[..] else {
            panic!("{found:?}");
        };
        assert_eq!(name, "isa_ab3_0");
        assert_eq!(rows.len(), 1);
        let count = &table.constraints[rows[0]];
        assert_eq!(count.kind(), RowKind::Linear);
        assert!(count.coefficients().any(|(_, k)| k == -64));
        assert_eq!(count.coefficients().filter(|(_, k)| *k == 1).count(), 64);

        match prove(&w.srel, &w.statement, &streams) {
            Err(ProveError::InvalidRow) => (),
            other => panic!("quotient {quotient:x}: {other:?}"),
        }
        assert!(accepts(
            without_rows(&w.srel, id, rows),
            &w.statement,
            &streams
        ));
    }
    Ok(())
}

#[test]
fn sha256_write_record_and_untaken_branch() -> Result<()> {
    let code = image("sha256")?;
    let (_, tr, rom) = run(code, 7000)?;
    let w = execute("sha256", 7000)?;
    // The value written is the last field of the retirement row.
    let new = w.srel.tables[0].num_hints as usize - 64;
    for tag in [0x33, 0x233, 0x103] {
        // ADD, XOR, LW
        let cycle = tr
            .pc
            .iter()
            .position(|i| opcode(rom[*i as usize]) == tag)
            .unwrap();
        for bit in [0, 31, 32, 63] {
            reject_bit(&w, 0, cycle, new + bit);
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
    reject_bit(&w, id, 0, 28 + 128);
    for (name, field) in [("isa_1a3_0", 64), ("isa_183_0", 128)] {
        let id = table_id(&w, name);
        let base = w.srel.tables[id].num_hints as usize - 128 - 14 - 17;
        reject_bit(&w, id, 0, base + field);
    }
    Ok(())
}

// A flipped statement byte alone is refused when the verifier compares
// the statement digest, before any equation is read. To reach the
// binding of a public value, change the statement and the public words
// of the exit row together, as a prover claiming another output would,
// and keep the execution. The exit row has no equation on a register or
// output word: the copy from the last Twist read is what refuses.
fn exit_links_bind(name: &str, code: &[u8], n: usize, bytes: &[usize]) {
    let (w, vk, proof) = accepted(name, code, n);
    let exit = w.srel.tables.len() - 1;
    for &byte in bytes {
        let mut claimed = w.statement.clone();
        claimed[byte] ^= 1;
        // The digest comparison, with the honest receipt.
        assert!(!vk.verify(&claimed, &proof));
        let changed = Patched {
            src: *w.streams().last().unwrap(),
            row: 0,
            public: vec![8 * byte],
            hints: vec![],
        };
        let mut streams = w.streams();
        streams[exit] = &changed;
        locally_valid(&w, &streams);
        match prove(&w.srel, &claimed, &streams) {
            Err(ProveError::Sumcheck) => (),
            other => panic!("public byte {byte}: {other:?}"),
        }
        assert!(
            accepts(
                without_link(&w.srel, exit_copy(&w, byte)),
                &claimed,
                &streams
            ),
            "byte {byte}"
        );
    }
}

/// The one copy into the 64-bit public word that holds this byte.
fn exit_copy(w: &Witness, byte: usize) -> usize {
    let exit = w.srel.tables.len() - 1;
    let wire = 2 + 64 * (byte as u32 / 8);
    let links = &w.srel.hotwire.as_ref().unwrap().bindings;
    let copies: Vec<usize> = (0..links.len())
        .filter(|&i| {
            matches!(links[i], WireLink::Copy(_, Port(t, 0, w), 64)
                if usize::from(t) == exit && w == wire)
        })
        .collect();
    assert_eq!(copies.len(), 1, "byte {byte}");
    copies[0]
}

// The image digest, the PC and x0 are fixed by equations of the exit row
// itself. The same consistent change is refused by the row found here.
// x0 is bound a second time, by the copy from its register cell.
fn exit_rows_bind(name: &str, code: &[u8], n: usize, byte: usize, copied: bool) {
    let w = build(name, code, n).unwrap();
    let exit = w.srel.tables.len() - 1;
    let mut claimed = w.statement.clone();
    claimed[byte] ^= 1;
    let changed = Patched {
        src: *w.streams().last().unwrap(),
        row: 0,
        public: vec![8 * byte],
        hints: vec![],
    };
    let mut streams = w.streams();
    streams[exit] = &changed;
    let found = local_violations(&w, &streams);
    let [(table, 0, rows)] = &found[..] else {
        panic!("{found:?}");
    };
    assert_eq!((table.as_str(), rows.len()), ("exit", 1), "byte {byte}");
    let row = &w.srel.tables[exit].constraints[rows[0]];
    assert_eq!(row.kind(), RowKind::Weighted, "byte {byte}");
    assert!(row.coefficients().any(|(w, _)| w == 2 + 8 * byte as u32));
    match prove(&w.srel, &claimed, &streams) {
        Err(ProveError::InvalidRow) => (),
        other => panic!("public byte {byte}: {other:?}"),
    }
    let mut rest = without_rows(&w.srel, exit, rows);
    if copied {
        match prove(&rest, &claimed, &streams) {
            Err(ProveError::Sumcheck) => (),
            other => panic!("public byte {byte}: {other:?}"),
        }
        rest = without_link(&rest, exit_copy(&w, byte));
    }
    assert!(accepts(rest, &claimed, &streams), "byte {byte}");
}

#[test]
fn final_ram_and_registers() -> Result<()> {
    let code = image("sha256")?;
    let w = execute("sha256", 7000)?;
    assert_eq!(
        &w.statement[296..304],
        &0x8f01cfea_ba7816bfu64.to_le_bytes()
    );
    // The first output word, and the stack pointer.
    exit_links_bind("sha256", code, 7000, &[296, 40 + 8 * 2]);
    // Short image writes a nonzero result to the output region.
    let code = program(&[0x00300537, 0x01700593, 0x00b53023, 0x73]);
    let w = build("store", &code, 3)?;
    assert_eq!(w.statement[296], 23);
    // x11, the first and the last byte of the first output word, and x31.
    exit_links_bind("store", &code, 3, &[128, 296, 303, 40 + 8 * 31]);
    // Image digest, PC and x0.
    for (byte, copied) in [(0, false), (31, false), (32, false), (40, true)] {
        exit_rows_bind("store", &code, 3, byte, copied);
    }
    Ok(())
}

// The public tie itself. The prover commits the honest exit row, whose
// public wires hold the true values, and binds the digest of a statement
// with one bit changed into the transcript and the receipt. A verifier
// given that statement passes the digest comparison and replays the same
// transcript. Each changed byte lies in the 328 tied bytes, not in the
// trailer, so what refuses is the verifier's comparison of the committed
// public wires with the statement bits it was handed.
#[test]
fn exit_statement_is_tied_to_the_committed_public_wires() -> Result<()> {
    let code = program(&[0x00300537, 0x01700593, 0x00b53023, 0x73]);
    let w = build("store", &code, 3)?;
    let vk = key("store", &code, 3);
    let engine = spliff_cpu::CpuEngine::scalar();
    let claim = |claimed: &[u8]| {
        spliff_prover::prove_claiming_for_tests(
            &engine,
            &w.srel,
            &w.statement,
            claimed,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            spliff_core::TerminalProfile::default(),
        )
        .unwrap()
    };
    // Claiming the true statement is the ordinary prover.
    assert!(vk.verify(&w.statement, &claim(&w.statement)));
    // Image digest, PC, x0, x11, and both ends of the output words.
    for byte in [0, 32, 40, 128, 296, 327] {
        let mut claimed = w.statement.clone();
        claimed[byte] ^= 1;
        let proof = claim(&claimed);
        let receipt = spliff_core::SpliffProof::from_bytes(&proof).unwrap();
        assert_eq!(receipt.statement_digest, *blake3::hash(&claimed).as_bytes());
        assert!(!vk.verify(&claimed, &proof), "byte {byte}");
    }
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

const LAYOUT: Layout = Layout {
    pc_bits: 3,
    time: 1,
    edge: None,
    image_bytes: 16,
    chase: false,
};

#[test]
fn all_m_encodings_and_exceptions() -> Result<()> {
    // Test the independent interpreter and the two halves of the arithmetic
    // relation on boundary values, including arbitrary high halves on W ops.
    let layout = LAYOUT;
    for word in [false, true] {
        for f in 0..8 {
            if word && matches!(f, 1..=3) {
                continue;
            }
            let tag = (if word { 0x3b } else { 0x33 }) | (f << 7) | 2048;
            let mut bindings = Vec::new();
            let t = kernel::circuit(layout, tag, 0, 0, &mut bindings);
            let count = match f {
                0 if word => 2,
                1 => 10,
                2 => 8,
                _ => 6,
            };
            assert_eq!(bindings.len(), count);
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
                product.write(f, word, |v, n| {
                    put(pos, v, n as u32);
                    pos += n as u32;
                });
                assert_eq!(pos, t.num_hints);
                let row = t.checked_row(&[], &h).unwrap();
                assert!(products_valid(&bindings, 0, &row));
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
    let (m, _, _) = run(&code, n)?;
    assert_eq!(m.pc, START + code.len() as u64 - 4);
    assert_eq!(m.regs[0], 0);
    assert_eq!(m.regs[3], 2);
    assert_eq!(m.regs[11], !0);
    assert_eq!(m.regs[15], 255);
    assert_eq!(m.ram[&0x300000], 0x0000_0001_0001_01ff);
    let (w, _, _) = accepted("control", &code, n);
    let id = table_id(&w, "isa_263_0");
    let p = w.srel.shout_roms[0].log_entries as usize;
    let mut h = inputs(&w, id, 0);
    let field = PC as usize + p;
    let next = (0..p).fold(0usize, |v, k| v | ((h[field + k] as usize) << k));
    for bit in 0..p {
        h[field + bit] = (next + 1) >> bit & 1 != 0;
    }
    assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&[], &h));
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
    let (w, _, _) = accepted("shifts", &code, n);
    assert_eq!(w.srel.shout_roms.len(), 1);
    for name in ["isa_0b3_0", "isa_2b3_0", "isa_6b3_0", "isa_0bb_0"] {
        let id = table_id(&w, name);
        for row in [0, 1, 31, 32, 63] {
            for bit in [0, 31, 32, 63] {
                reject_bit(&w, id, row, RESULT as usize + bit);
            }
        }
    }
    Ok(())
}

#[test]
fn noncanonical_division_witnesses() {
    let layout = LAYOUT;
    // Supply both halves of an internally consistent product and adjust
    // the result too. Only the strict bound and zero rule distinguish them.
    for f in [4, 5, 6, 7] {
        let tag = 0x833 | (f << 7);
        let t = kernel::circuit(layout, tag, 0, 0, &mut Vec::new());
        for (d, q, r, valid) in [
            (3u64, 3u64, 1u64, true),
            (3, 2, 4, false),
            // The product fits, but the sum would wrap to 10.
            ((1 << 63) - 1, 2, 12, false),
            (0, !0, 10, true),
            (0, 0, 10, false),
        ] {
            assert_eq!(d.wrapping_mul(q).wrapping_add(r), 10);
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
            multiply::Product { a: q, b: d, rem: r }.write(f, false, |v, n| {
                put(pos, v, n as u32);
                pos += n as u32;
            });
            assert_eq!(t.check_forward_satisfies_matrix(&[], &h), valid);
        }
    }
}

fn rtype(op: u32, f: u32, top: u32, rd: u32, a: u32, b: u32) -> u32 {
    top << 25 | b << 20 | a << 15 | f << 12 | rd << 7 | op
}
fn itype(op: u32, f: u32, rd: u32, a: u32, imm: u32) -> u32 {
    (imm & 0xfff) << 20 | a << 15 | f << 12 | rd << 7 | op
}

/// The kernel table of one test instruction and the value it must write.
struct Case {
    table: String,
    expected: u64,
}

// AND, OR, XOR and their immediate forms, and the six immediate shifts,
// over all-ones, zero, the sign bit alone, bit 31 alone, all but the sign
// and a mixed pattern. Shift amounts 0, 1, 31, 32 and 63 (0, 1 and 31
// for the word forms). The expected values come from Rust's operators.
fn logic_and_shift_program() -> (Vec<u8>, usize, usize, Vec<Case>) {
    let mut words = vec![
        itype(0x13, 0, 1, 0, 0xfff), // x1 = -1
        itype(0x13, 0, 2, 0, 0),     // x2 = 0
        itype(0x13, 0, 3, 0, 1),
        itype(0x13, 1, 3, 3, 63), // x3 = 1 << 63
        itype(0x13, 0, 4, 0, 1),
        itype(0x13, 1, 4, 4, 31), // x4 = 1 << 31
        0x89abc2b7,               // lui x5,0x89abc
        itype(0x13, 0, 5, 5, 0xdef),
        itype(0x13, 1, 6, 5, 29),
        rtype(0x33, 4, 0, 5, 5, 6), // x5 ^= x5 << 29
        itype(0x13, 5, 6, 1, 1),    // x6 = -1 >> 1
    ];
    let low = 0xffff_ffff_89ab_bdefu64;
    let values = [0, !0, 0, 1 << 63, 1 << 31, low ^ (low << 29), !0 >> 1];
    let mut cases = vec![];
    let setup = words.len();
    let logic = |f: u32, x: u64, y: u64| match f {
        7 => x & y,
        6 => x | y,
        _ => x ^ y,
    };
    for f in [7, 6, 4] {
        for a in 1..7 {
            for b in 1..7 {
                words.push(rtype(0x33, f, 0, 10, a, b));
                cases.push(Case {
                    table: format!("isa_{:03x}_0", 0x33 | f << 7),
                    expected: logic(f, values[a as usize], values[b as usize]),
                });
            }
            for imm in [0u32, 0xfff, 0x7ff, 0x800, 0x555] {
                words.push(itype(0x13, f, 10, a, imm));
                let extended = ((imm << 20) as i32 >> 20) as u64;
                cases.push(Case {
                    table: format!("isa_{:03x}_0", 0x13 | f << 7),
                    expected: logic(f, values[a as usize], extended),
                });
            }
        }
    }
    for (op, amounts) in [(0x13, &[0u32, 1, 31, 32, 63][..]), (0x1b, &[0, 1, 31])] {
        for (f, arithmetic) in [(1, false), (5, false), (5, true)] {
            for &s in amounts {
                for a in 1..7 {
                    let x = values[a as usize];
                    words.push(itype(op, f, 10, a, u32::from(arithmetic) << 10 | s));
                    let expected = match (op, f, arithmetic) {
                        (0x13, 1, _) => x << s,
                        (0x13, _, false) => x >> s,
                        (0x13, _, true) => (x as i64 >> s) as u64,
                        (_, 1, _) => ((x as u32) << s) as i32 as u64,
                        (_, _, false) => (x as u32 >> s) as i32 as u64,
                        (_, _, true) => (x as i32 >> s) as u64,
                    };
                    let tag = op | f << 7 | u32::from(arithmetic) << 10;
                    cases.push(Case {
                        table: format!("isa_{tag:03x}_{s}"),
                        expected,
                    });
                }
            }
        }
    }
    let n = words.len();
    assert_eq!(n, setup + cases.len());
    words.push(0x73);
    let code = program(&words);
    let (m, t, _) = run(&code, n).unwrap();
    assert_eq!(m.regs[1..7], values[1..]);
    for (case, operands) in cases.iter().zip(&t.operands[setup..]) {
        assert_eq!(operands[3], case.expected, "{}", case.table);
    }
    (code, n, setup, cases)
}

fn kernels(cases: &[Case]) -> Vec<&str> {
    let mut names: Vec<&str> = cases.iter().map(|c| c.table.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    // Six logic kernels, three shifts by five amounts, three by three.
    assert_eq!(names.len(), 6 + 3 * 5 + 3 * 3);
    names
}

// The real prover and verifier accept the trace, no instruction of it
// touches the byte table, and none of these kernels has inputs beyond
// the instruction record, XOR excepted with its 64 product wires.
#[test]
fn logic_and_constant_shift_traces_are_accepted() {
    let (code, n, _, cases) = logic_and_shift_program();
    let (w, _, _) = accepted("logic", &code, n);
    assert!(w.srel.tables.iter().all(|t| t.name != "byte_ops"));
    assert_eq!(w.srel.shout_roms.len(), 1);
    locally_valid(&w, &w.streams());
    let record = table_id(&w, "isa_013_0");
    let record = &w.srel.tables[record];
    assert_eq!(record.num_hints + 2 + 1, record.num_wires - 2);
    for name in kernels(&cases) {
        let rows = cases.iter().filter(|c| c.table == name).count() as u64;
        // The setup also shifts left by 63, 31 and 29, right by 1, and
        // uses one XOR.
        let setup = matches!(
            name,
            "isa_093_63" | "isa_093_31" | "isa_293_1" | "isa_233_0"
        );
        let id = table_id(&w, name);
        let t = &w.srel.tables[id];
        assert_eq!(
            w.streams[id].total_rows(),
            rows + u64::from(setup),
            "{name}"
        );
        assert_eq!(t.num_hints, record.num_hints, "{name}");
        let products = if name == "isa_233_0" || name == "isa_213_0" {
            64
        } else {
            0
        };
        // Two constants, the record and the XOR carries.
        assert_eq!(t.num_wires, 2 + t.num_hints + products, "{name}");
    }
}

// One flipped result bit violates exactly one equation of the kernel
// row, of the expected form on the expected wires, and the prover
// refuses a witness whose only fault is that equation.
#[test]
fn logic_and_constant_shift_results_are_bound() {
    let (code, n, setup, cases) = logic_and_shift_program();
    let w = build("logic", &code, n).unwrap();
    let (x, y, result) = (2 + RS1 + 6, 2 + RS2 + 6, 2 + RESULT);
    let names = kernels(&cases);
    for (k, &name) in names.iter().enumerate() {
        let id = table_id(&w, name);
        let t = &w.srel.tables[id];
        let tag = u32::from_str_radix(&name[4..7], 16).unwrap();
        for row in 0..w.streams[id].total_rows() as usize {
            let honest = inputs(&w, id, row);
            for bit in [0u32, 1, 30, 31, 32, 33, 62, 63] {
                let mut h = honest.clone();
                h[(RESULT + bit) as usize] ^= true;
                let rows = violated(t, &[], &h);
                assert_eq!(rows.len(), 1, "{name} row {row} bit {bit}");
                let c = &t.constraints[rows[0]];
                let terms: Vec<_> = c.coefficients().collect();
                let r = result + bit;
                // The second operand of an immediate form is the
                // sign-extended 32-bit immediate.
                let rhs = if tag & 32 != 0 {
                    y + bit
                } else {
                    2 + IMM + bit.min(31)
                };
                match (tag & 127, tag >> 7 & 7) {
                    (0x13 | 0x33, 7) => {
                        assert_eq!(c.kind(), RowKind::Product(x + bit, rhs));
                        assert_eq!(terms, [(r, 1)]);
                    }
                    (0x13 | 0x33, 6) => {
                        assert_eq!(c.kind(), RowKind::Product(x + bit, rhs));
                        assert_eq!(terms, [(x + bit, 1), (rhs, 1), (r, -1)]);
                    }
                    (0x13 | 0x33, 4) => {
                        assert_eq!(c.kind(), RowKind::Linear);
                        let [a, b, (_, -2), last] = terms[..] else {
                            panic!("{terms:?}");
                        };
                        assert_eq!([a, b, last], [(x + bit, 1), (rhs, 1), (r, -1)]);
                    }
                    (0x13 | 0x1b, 1 | 5) => {
                        // One of the two 32-bit result equalities.
                        assert_eq!(c.kind(), RowKind::Weighted);
                        assert!(terms.contains(&(r, 1 << (bit % 32))));
                    }
                    other => panic!("{name}: {other:?}"),
                }
            }
        }
        // Once per opcode: let the last instruction of this kernel retire
        // last and carry one flipped bit through the retirement row, the
        // register table and the statement. Only the kernel row is left
        // to object, and the prover evaluates it before it sends any
        // message of the argument.
        if names.get(k + 1).is_some_and(|next| next[..7] == name[..7]) {
            continue;
        }
        let index = cases.iter().rposition(|c| c.table == name).unwrap();
        let n = setup + index + 1;
        let forged = substituted("logic", &code, n, cases[index].expected ^ 1 << 63).unwrap();
        let id = table_id(&forged, name);
        let last = forged.streams[id].total_rows() - 1;
        let found = local_violations(&forged, &forged.streams());
        let [(table, at, rows)] = &found[..] else {
            panic!("{name}: {found:?}");
        };
        assert_eq!((table.as_str(), *at, rows.len()), (name, last, 1));
        let top = result + 63;
        assert!(forged.srel.tables[id].constraints[rows[0]]
            .coefficients()
            .any(|(w, _)| w == top));
        match prove(&forged.srel, &forged.statement, &forged.streams()) {
            Err(ProveError::InvalidRow) => (),
            other => panic!("{name}: {other:?}"),
        }
        assert!(
            accepts(
                without_rows(&forged.srel, id, rows),
                &forged.statement,
                &forged.streams()
            ),
            "{name}"
        );
    }
}

// A constant-shift kernel is built for one amount. A row whose
// instruction carries another amount, with the result of that other
// shift, breaks the equation on the immediate field.
#[test]
fn constant_shift_kernel_checks_its_amount() {
    for tag in [0x093, 0x293, 0x693, 0x09b, 0x29b, 0x69b] {
        let word = tag & 8 != 0;
        let t = kernel::circuit(LAYOUT, tag, 5, 0, &mut vec![]);
        assert_eq!(t.num_hints, LAYOUT.size());
        let x = 0x8123_4567_89ab_cdefu64;
        let shifted = |s: u32| match tag {
            0x093 => x << s,
            0x293 => x >> s,
            0x693 => (x as i64 >> s) as u64,
            0x09b => ((x as u32) << s) as i32 as u64,
            0x29b => (x as u32 >> s) as i32 as u64,
            _ => (x as i32 >> s) as u64,
        };
        let row = |s: u32| {
            let mut h = vec![false; t.num_hints as usize];
            let mut put = |off: u32, v: u64, len: u32| {
                for i in 0..len {
                    h[(off + i) as usize] = v >> i & 1 != 0;
                }
            };
            put(0, tag.into(), 12);
            put(IMM, u64::from(tag & 1024 | s), 32);
            put(RS1 + 6, x, 64);
            put(RESULT, shifted(s), 64);
            put(LAYOUT.next(), 1, 3);
            h
        };
        assert!(violated(&t, &[], &row(5)).is_empty(), "tag {tag:x}");
        let amount = |c: &SparseRow| {
            c.kind() == RowKind::Weighted
                && c.coefficients()
                    .all(|(w, _)| w < 2 || (2 + IMM..2 + IMM + 6).contains(&w))
        };
        assert_eq!(t.constraints.iter().filter(|c| amount(c)).count(), 1);
        for other in [4, 6, 37] {
            if word && other > 31 {
                continue;
            }
            let rows = violated(&t, &[], &row(other));
            // The amount, and the result equalities that now disagree.
            assert!(rows.len() > 1, "tag {tag:x} amount {other}");
            assert!(rows.iter().any(|&k| amount(&t.constraints[k])));
        }
    }
}

// Evaluate complete tiles and an unaligned tail with the same checked
// schedule. Replay the fixed links independently of the stream writer.
#[test]
fn packed_rv64im_links_and_tamper() -> Result<()> {
    let mut words = vec![0x89abc0b7, 0xdef08093, 0x00300537];
    for s in 0..=64 {
        words.push(itype(0x13, 0, 2, 0, s));
        for op in [0x33, 0x3b] {
            for (top, f) in [(0, 1), (0, 5), (32, 5)] {
                words.push(rtype(op, f, top, 3, 1, 2));
            }
            if matches!(s, 0 | 1 | 3 | 63) {
                for f in 0..8 {
                    if op == 0x33 || !matches!(f, 1..=3) {
                        words.push(rtype(op, f, 1, 3, 1, 2));
                    }
                }
            }
        }
    }
    for (f, lane) in [(3, 0), (2, 4), (1, 2), (0, 1)] {
        words.push(1 << 20 | 10 << 15 | f << 12 | lane << 7 | 0x23);
    }
    for f in 0..7 {
        words.push(itype(3, f, 3, 10, 0));
    }
    let n = words.len();
    words.push(0x73);
    let vm = build("packed", &program(&words), n)?;
    let reg = table_id(&vm, "registers");
    reject_bit(&vm, reg, 1, (memory::OLD - 2 + 63) as usize);
    reject_bit(&vm, table_id(&vm, "isa_6b3_0"), 63, RESULT as usize + 63);
    reject_bit(&vm, table_id(&vm, "isa_ab3_0"), 0, RESULT as usize + 7);
    let store = table_id(&vm, "isa_1a3_0");
    reject_bit(&vm, store, 0, vm.srel.tables[store].num_hints as usize - 1);
    let rollup = rollup::execute(rollup::Chain::example(2)?)?.witness;
    assert!(rollup.srel.tables[0].num_wires < 211_357);
    for w in [vm, execute("fibonacci", 511)?, rollup] {
        let hw = w.srel.hotwire.as_ref().unwrap();
        let mut tables = vec![];
        for (id, (t, s)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
            let n = s.total_rows() as usize;
            let pitch = n.div_ceil(32);
            let mut p = vec![0; n * t.public_ties.div_ceil(32) as usize];
            let mut h = vec![!0; pitch * t.num_hints as usize];
            s.fill_batch(0, n, &mut p, &mut h);
            let mut eval = t.row_evaluator().unwrap();
            let mut rows = vec![];
            for i in 0..n {
                let row = eval
                    .evaluate_packed(&p, &h, n, i)
                    .unwrap_or_else(|| panic!("{} row {i}", t.name));
                assert!(products_valid(&hw.bindings, id, row), "{} row {i}", t.name);
                rows.push(row.to_vec());
            }
            if n >= 65 {
                let mut tail = vec![!0; 2 * t.num_hints as usize];
                s.fill_batch(1, 63, &mut [], &mut tail);
                assert!(tail.chunks_exact(2).all(|x| x[1] >> 31 == 0));
                for i in [0, 30, 31, 32, 62] {
                    assert_eq!(
                        eval.evaluate_packed(&[], &tail, 63, i).unwrap(),
                        rows[i + 1]
                    );
                }
            }
            if t.name == "rv64im_block" {
                rows[0][258] ^= true;
                assert!(!t.check_assignment(&rows[0]));
                rows[0][258] ^= true;
            }
            tables.push(rows);
        }
        for (id, _, start, end) in &hw.regions {
            for pair in tables[*id as usize].windows(2) {
                assert!(end
                    .iter()
                    .zip(start)
                    .all(|(&a, &b)| pair[0][a as usize] == pair[1][b as usize]));
            }
        }
        let read = |Port(id, row, wire): Port, n: usize| {
            &tables[id as usize][row as usize][wire as usize..][..n]
        };
        for link in &hw.bindings {
            for i in 0..link.repetitions() {
                match link.instance(i).unwrap() {
                    WireLink::Copy(a, b, n) => assert_eq!(read(a, n.into()), read(b, n.into())),
                    WireLink::Pin(a, n, v) => assert!(read(a, n.into())
                        .iter()
                        .enumerate()
                        .all(|(i, &b)| b == (v >> i & 1 != 0))),
                    _ => {}
                }
            }
        }
    }
    Ok(())
}
