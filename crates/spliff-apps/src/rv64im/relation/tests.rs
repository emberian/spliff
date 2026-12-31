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

#[derive(Clone, Copy, Default)]
struct Site {
    id: usize,
    row: usize,
    slot: kernel::Slot,
}

fn hint(t: &TableSpec, wire: u32) -> usize {
    t.forward_schedule
        .iter()
        .find_map(|op| match *op {
            BitSliceOp::Hint { dst, hint_idx } if dst == wire => Some(hint_idx as usize),
            _ => None,
        })
        .unwrap()
}

// Recover a cycle's position independently of the packed stream.
fn sites(code: &[u8], n: usize) -> Vec<Site> {
    let (m, trace, rom) = run(code, n).unwrap();
    let layout = Layout {
        pc_bits: rom.len().next_power_of_two().ilog2().max(3) as u8,
        time: n.next_power_of_two().ilog2().max(1) as u8,
        image_bytes: code.len() as u32,
        chase: sparse_pairs(&trace),
    };
    let data = Data::new(trace, rom, (m.pc - START) / 4);
    let mut out = vec![Site::default(); n];
    for batch in layout.compile(&data, groups(&data), code, &mut vec![], &mut vec![]) {
        for block in batch.blocks {
            for (row, (start, _)) in block.starts.into_iter().enumerate() {
                for (off, &slot) in block.slots.iter().enumerate() {
                    out[start as usize + off] = Site {
                        id: block.id as usize,
                        row,
                        slot,
                    };
                }
            }
        }
    }
    assert!(out.iter().all(|s| s.id != 0));
    out
}

fn public_bits(w: &Witness, id: usize) -> Vec<bool> {
    (0..w.srel.tables[id].public_ties as usize)
        .map(|i| w.statement[i / 8] >> (i % 8) & 1 != 0)
        .collect()
}

fn inputs(w: &Witness, id: usize, row: usize) -> Vec<bool> {
    let t = &w.srel.tables[id];
    let mut public = vec![0; t.public_ties.div_ceil(32) as usize];
    let mut h = vec![0; t.num_hints as usize];
    w.streams[id].fill_batch(row as u64, 1, &mut public, &mut h);
    let hints = h.into_iter().map(|x| x != 0).collect::<Vec<_>>();
    assert!(
        t.check_forward_satisfies_matrix(&public_bits(w, id), &hints),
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
        t.checked_row(&public_bits(w, id), h)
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
/// the trace, the statement and every fixed link agree with the
/// substituted value. Only the slot of that last
/// retirement still carries the auxiliary inputs of the true result.
fn substituted(name: &str, code: &[u8], n: usize, result: u64) -> Result<Witness> {
    let (mut m, mut t, rom) = run(code, n)?;
    let d = rom[*t.pc.last().unwrap() as usize];
    assert_ne!(d.rd, 0);
    let last = t.operands.last_mut().unwrap();
    last[2] = result;
    m.regs[d.rd] = result;
    witness(name, code, m, t, rom)
}

/// Recompute both low-window carries from the five tile values.
fn product_inputs(tiles: &[u64]) -> Vec<bool> {
    let mut sums = [0u64; 2];
    for (tile, &value) in multiply::tiles(true).zip(tiles) {
        assert_eq!(value >> tile.width(), 0);
        for bit in 0..tile.width().min(64 - tile.a - tile.b) {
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
        carry = total >> 32;
        assert!(carry < 8);
        carries |= carry << (3 * limb);
    }
    put(carries, 6);
    for (tile, &value) in multiply::tiles(true).zip(tiles) {
        put(value, tile.width());
    }
    assert_eq!(out.len() as u32, multiply::hints(0, false));
    out
}

fn last_cycle(code: &[u8], n: usize, tag: u32) -> Result<(usize, [u64; 3])> {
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
        let code = image(name)?;
        let loc = sites(code, 128);
        let site = loc[last_cycle(code, 128, 0x833)?.0];
        let t = &w.srel.tables[site.id];
        assert_eq!(multiply::hints(0, false), 222);
        let base = hint(t, site.slot.aux);
        for bit in [0, 2, 3, 5, 6, 61, 62, 117, 118, 149, 150, 205, 206, 221] {
            reject_bit(&w, site.id, site.row, base + bit);
        }
        let div = loc[last_cycle(code, 128, 0xab3)?.0];
        let t = &w.srel.tables[div.id];
        for wire in [div.slot.z, div.slot.aux] {
            reject_bit(&w, div.id, div.row, hint(t, wire));
        }
    }
    Ok(())
}

#[test]
fn product_link_width_and_wire_bounds() -> Result<()> {
    let mut w = execute("mul_chain50", 128)?;
    let id = table_id(&w, "alu_step");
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
fn product_links_bind_discarded_tile_bits() -> Result<()> {
    // Change the discarded top bit of the last 8x8 product. It does
    // not enter a limb equation but the whole product is still bound.
    for n in [1, 129] {
        let mut words = vec![0x020000b3; n];
        words.push(0x73);
        let code = program(&words);
        let w = build("mul", &code, n)?;
        let Site { id, row, slot } = sites(&code, n)[n - 1];
        let end = hint(&w.srel.tables[id], slot.aux) + multiply::hints(0, false) as usize;
        let changed = Patched {
            src: w.streams[id].as_ref(),
            row: row as u64,
            public: vec![],
            hints: vec![(end - 1, true)],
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
// the rest of the execution uses the forged value. The five product links
// of the kernel are the only statement about a*b itself.
#[test]
fn forged_product_is_refused_by_its_product_link() -> Result<()> {
    let code = image("mul_chain50")?;
    let (cycle, [x, y, z]) = last_cycle(code, 128, 0x833)?;
    assert_eq!(z, x.wrapping_mul(y));
    let w = substituted("mul_chain50", code, cycle + 1, z.wrapping_add(1 << 32))?;
    let Site { id, row, slot } = sites(code, cycle + 1)[cycle];
    let table = &w.srel.tables[id];
    let honest = multiply::Product::new(x, y, 0, false);
    let mut tiles: Vec<u64> = multiply::tiles(true).map(|t| t.product(honest)).collect();
    tiles[0] += 1 << 32;
    let forged = product_inputs(&tiles);
    let first = hint(table, slot.aux);
    let row = row as u64;
    let kernel = Patched::hints(w.streams[id].as_ref(), row, first, &forged);
    let mut streams = w.streams();
    streams[id] = &kernel;
    locally_valid(&w, &streams);

    let links = &w.srel.hotwire.as_ref().unwrap().bindings;
    let products: Vec<usize> = (0..links.len())
        .filter(|&i| matches!(links[i], WireLink::Product { table,out, .. } if table == id as u16 && (slot.aux+6..slot.aux+222).contains(&out)))
        .collect();
    assert_eq!(products.len(), 5);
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
    let (cycle, [x, b, q]) = last_cycle(code, 128, 0xab3)?;
    let r = x % b;
    assert!(q == x / b && q > 0 && r.checked_add(b).is_some());
    let w = substituted("mul_chain50", code, cycle + 1, q - 1)?;
    let Site { id, row, slot } = sites(code, cycle + 1)[cycle];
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
    let first = hint(table, slot.aux);
    let row = row as u64;
    let kernel = Patched::hints(w.streams[id].as_ref(), row, first, &forged);
    let mut streams = w.streams();
    streams[id] = &kernel;

    // Exactly one equation of one row fails: less + div_zero = 1, where
    // div_zero selects the all-ones quotient when b = 0.
    let found = local_violations(&w, &streams);
    let [(name, at, rows)] = &found[..] else {
        panic!("{found:?}");
    };
    assert_eq!(
        (name.as_str(), *at, rows.len()),
        (table.name.as_str(), row, 1)
    );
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
    let (_, [x, b, q]) = last_cycle(&code, 2, 0xab3)?;
    assert_eq!((x, b, q), (10, 0, !0));
    for quotient in [!0 ^ (1 << 7), 0] {
        let w = substituted("divide", &code, 2, quotient)?;
        let Site { id, row, slot } = sites(&code, 2)[1];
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
        let first = hint(table, slot.aux);
        let kernel = Patched::hints(w.streams[id].as_ref(), row as u64, first, &forged);
        let mut streams = w.streams();
        streams[id] = &kernel;

        // The count cannot reach 64 with even one quotient bit clear.
        let found = local_violations(&w, &streams);
        let [(name, 0, rows)] = &found[..] else {
            panic!("{found:?}");
        };
        assert_eq!(name, &table.name);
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
    let loc = sites(code, 7000);
    // SSA definitions are computed, not result hints. Corrupt the
    // committed assignment directly, including an upper carry limb.
    for tag in [0x33, 0x233] {
        let (site, result) = loc
            .iter()
            .zip(&tr.pc)
            .filter_map(|(s, &pc)| {
                if opcode(rom[pc as usize]) != tag {
                    return None;
                }
                let z = s.slot.result?;
                z.iter().any(|&w| w > 1).then_some((s, z))
            })
            .next()
            .unwrap();
        let t = &w.srel.tables[site.id];
        let mut wires = t
            .checked_row(&public_bits(&w, site.id), &inputs(&w, site.id, site.row))
            .unwrap();
        for bit in [0, 31, 32, 63] {
            let dst = result[bit] as usize;
            if dst <= 1 {
                continue;
            }
            wires[dst] ^= true;
            assert!(!t.check_assignment(&wires));
            wires[dst] ^= true;
        }
    }
    let s = loc
        .iter()
        .find(|s| matches!(s.slot.access, memory::Access::Image { bits: 1.., .. }))
        .unwrap();
    reject_bit(&w, s.id, s.row, hint(&w.srel.tables[s.id], s.slot.aux));
    let (cycle, &ip) = tr
        .pc
        .iter()
        .enumerate()
        .find(|&(i, &ip)| opcode(rom[ip as usize]) == 0xe3 && tr.pc[i + 1] == ip + 1)
        .unwrap();
    let Site { id, row, slot } = loc[cycle];
    let mut h = inputs(&w, id, row);
    let target = ip as i64 + rom[ip as usize].imm as i64 / 4;
    assert_ne!(i64::from(tr.pc[cycle + 1]), target);
    let field = hint(&w.srel.tables[id], slot.aux);
    for bit in 0..9 {
        h[field + bit] = target >> bit & 1 != 0;
    }
    assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&public_bits(&w, id), &h));
    Ok(())
}

#[test]
fn pointer_chase_address_and_store() -> Result<()> {
    let code = image("ram_pointer_chase")?;
    let w = execute("ram_pointer_chase", 83_000)?;
    let id = table_id(&w, "ram");
    let t = &w.srel.tables[id];
    let mut row = t.checked_row(&[], &inputs(&w, id, 0)).unwrap();
    row[3] ^= true;
    assert!(!t.check_assignment(&row));
    let loc = sites(code, 83_000);
    let (_, tr, rom) = run(code, 83_000)?;
    for tag in [0x1a3, 0x183] {
        let cycle = tr
            .pc
            .iter()
            .position(|i| opcode(rom[*i as usize]) == tag)
            .unwrap();
        let Site { id, row, slot } = loc[cycle];
        reject_bit(&w, id, row, hint(&w.srel.tables[id], slot.aux));
        if tag == 0x1a3 {
            let t = &w.srel.tables[id];
            let mut wires = t.checked_row(&[], &inputs(&w, id, row)).unwrap();
            let bit = slot.store.unwrap()[51] as usize;
            assert!(bit >= 2);
            wires[bit] ^= true;
            assert!(!t.check_assignment(&wires));
        }
    }
    Ok(())
}

// A flipped statement byte alone is refused when the verifier compares
// the statement digest, before any equation is read. To reach the
// binding of a public value, change the statement and the public words
// of the exit row together, as a prover claiming another output would,
// and keep the execution. The exit row has no equation on a register or
// output word. The copy from the last producer or RAM snapshot refuses it.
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

/// Locate the run binding the first bit of this public byte.
fn exit_copy(w: &Witness, byte: usize) -> usize {
    exit_bit(w, 8 * byte)
}

fn exit_bit(w: &Witness, bit: usize) -> usize {
    let exit = w.srel.tables.len() - 1;
    let wire = 2 + bit as u32;
    let links = &w.srel.hotwire.as_ref().unwrap().bindings;
    let copies: Vec<usize> = (0..links.len())
        .filter(|&i| {
            matches!(links[i], WireLink::Copy(_, Port(t, 0, w), n)
                if usize::from(t) == exit && w <= wire && wire < w+u32::from(n))
        })
        .collect();
    assert_eq!(copies.len(), 1, "bit {bit}");
    copies[0]
}

// The image digest, the PC and x0 are fixed by equations of the exit row
// itself. The same consistent change is refused by the row found here.
// x0 is bound a second time by the chain of copies from the zero word.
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
    image_bytes: 16,
    chase: false,
};

// Single-slot schedules for exhaustive independent arithmetic vectors.
fn isolated(d: Decoded) -> (TableSpec, Vec<WireLink>, kernel::Slot) {
    let data = Data {
        direct: memory::Pages::default(),
        live: vec![Live {
            read: [64; 2],
            write: 64,
        }],
        trace: Trace {
            pc: vec![0],
            operands: vec![[0; 3]],
            mem: vec![],
        },
        rom: vec![d],
        final_pc: 1,
    };
    let mut t = table("alu_step", 0);
    kernel::begin(&mut t);
    let mut links = vec![];
    let slot = LAYOUT.block(
        &mut t,
        0,
        &mut links,
        &mut vec![],
        &[0; 16],
        &data,
        &[(0, 0)],
        &[(0, d, None)],
    )[0];
    kernel::finish(&mut t);
    (t, links, slot)
}
fn single(d: Decoded) -> (TableSpec, Vec<WireLink>) {
    let (t, l, _) = isolated(d);
    (t, l)
}

#[test]
fn all_m_encodings_and_exceptions() -> Result<()> {
    // Test the independent interpreter and the two halves of the arithmetic
    // relation on boundary values, including arbitrary high halves on W ops.
    for word in [false, true] {
        for f in 0..8 {
            if word && matches!(f, 1..=3) {
                continue;
            }
            let (t, bindings) =
                single(decode(rtype(if word { 0x3b } else { 0x33 }, f, 1, 3, 1, 2)));
            let count = match f {
                0 if word => 2,
                0 => 5,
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
                put(0, x, 64);
                put(64, y, 64);
                let width = if word { 32 } else { 64 };
                put(128, z, width);
                let mut pos = 128 + width;
                product.write(f, word, |v, n| {
                    put(pos, v, n as u32);
                    pos += n as u32;
                });
                assert_eq!(pos, t.num_hints);
                let row = t.checked_row(&[], &h).unwrap();
                assert!(products_valid(&bindings, 0, &row));
                h[128] ^= true;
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
    let Site { id, row, slot } = sites(&code, n)[last_cycle(&code, n, 0x263)?.0];
    let p = w.srel.hotwire.as_ref().unwrap().regions[0].2.len();
    let mut h = inputs(&w, id, row);
    let field = hint(&w.srel.tables[id], slot.aux);
    let next = (0..p).fold(0usize, |v, k| v | ((h[field + k] as usize) << k));
    for bit in 0..p {
        h[field + bit] = (next + 1) >> bit & 1 != 0;
    }
    assert!(!w.srel.tables[id].check_forward_satisfies_matrix(&[], &h));
    Ok(())
}

#[test]
fn register_shift_costs() {
    // Include the result and exclude the two live-in registers. The old
    // (hints, links) were (400, 5), (392, 5), (458, 7) for SLL/SRL/SRA.
    for (op, hints, products, wires, fill) in [(0x33, 148, 2, 276, 18), (0x3b, 82, 1, 114, 16)] {
        for (top, f) in [(0, 1), (0, 5), (32, 5)] {
            let (t, links, slot) = isolated(decode(rtype(op, f, top, 3, 1, 2)));
            assert_eq!((t.num_hints - 128, links.len()), (hints, products));
            assert_eq!(
                t.num_wires - slot.z,
                wires + if top == 32 { fill } else { 0 }
            );
            assert_eq!(t.onehot_chunks.len(), 2);
            assert_eq!(t.onehot_chunks[0].log_width, 4);
            assert_eq!(t.onehot_chunks[1].log_width, products as u8);
        }
    }
}

#[test]
fn register_shifts_all_counts() {
    for op in [0x33, 0x3b] {
        for (top, f) in [(0, 1), (0, 5), (32, 5)] {
            let d = decode(rtype(op, f, top, 3, 1, 2));
            let shift = shift::Shift::new(opcode(d)).unwrap();
            let (t, links, slot) = isolated(d);
            assert!(links.iter().all(|l| matches!(
                l,
                WireLink::Product {
                    a_bits: 32,
                    b_bits: 16,
                    ..
                }
            )));
            for x in [
                0,
                1,
                1 << 31,
                i64::MIN as u64,
                u64::MAX,
                0x0123_4567_89ab_cdef,
                0xfedc_ba98_7654_3210,
            ] {
                for y in (0..64).chain([u64::MAX]) {
                    let s = y as u32;
                    let z = match opcode(d) {
                        0xb3 => x.wrapping_shl(s),
                        0x2b3 => x.wrapping_shr(s),
                        0x6b3 => (x as i64).wrapping_shr(s) as u64,
                        0xbb => (x as i32).wrapping_shl(s) as u64,
                        0x2bb => (x as u32).wrapping_shr(s) as i32 as u64,
                        0x6bb => (x as i32).wrapping_shr(s) as u64,
                        _ => unreachable!(),
                    };
                    let mut buf = [0; 5];
                    let mut r = Row {
                        data: &mut buf,
                        pos: 0,
                    };
                    r.put(x, 64);
                    r.put(y, 64);
                    r.put(z & (u64::MAX >> (64 - slot.width)), slot.width as usize);
                    shift.write(&mut r, x, y);
                    assert_eq!(r.pos, t.num_hints as usize);
                    let h: Vec<_> = (0..r.pos)
                        .map(|i| buf[i / 64] >> (i % 64) & 1 != 0)
                        .collect();
                    let mut row = t.checked_row(&[], &h).unwrap();
                    assert!(products_valid(&links, 0, &row));
                    for (i, wire) in slot.result.unwrap().into_iter().enumerate() {
                        assert_eq!(row[wire as usize], z >> i & 1 != 0);
                    }
                    // With x=0, a different valid digit gives the same products
                    // and result. Only its equations against y can reject it.
                    if x == 0 {
                        for chunk in &t.onehot_chunks {
                            let start = chunk.base_wire as usize;
                            let range = start..start + (1 << chunk.log_width);
                            row[range.clone()].rotate_left(1);
                            assert!(!t.check_assignment(&row));
                            row[range].rotate_right(1);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn register_shift_rejects_tampering() -> Result<()> {
    // SRA of -2^31 by 17 uses both a partial and a whole group of sign fill.
    let code = program(&[0x800000b7, 0x01100113, rtype(0x33, 5, 32, 3, 1, 2), 0x73]);
    let (w, vk, mut proof) = accepted("sra", &code, 3);
    let z = ((-1i64 << 31) >> 17) as u64;
    let forged = substituted("sra", &code, 3, z ^ 1)?;
    assert!(!vk.verify(&forged.statement, &proof));
    *proof.last_mut().unwrap() ^= 1;
    assert!(!vk.verify(&w.statement, &proof));
    assert!(matches!(
        prove(&forged.srel, &forged.statement, &forged.streams()),
        Err(ProveError::InvalidRow)
    ));

    // Changing bit 31 of the rotated low limb as well makes the mux
    // consistent with the wrong result. The product link must still fail.
    let Site { id, row, slot } = sites(&code, 3)[2];
    let bit = hint(&w.srel.tables[id], slot.aux) + 16 + 4 + 31;
    let changed = Patched::hints(forged.streams[id].as_ref(), row as u64, bit, &[true]);
    let mut streams = forged.streams();
    streams[id] = &changed;
    locally_valid(&forged, &streams);
    assert!(matches!(
        prove(&forged.srel, &forged.statement, &streams),
        Err(ProveError::Sumcheck)
    ));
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
    assert!(w.srel.shout_roms.is_empty());
    let loc = sites(&code, n);
    let rom = decode_image(&code)?;
    for tag in [0xb3, 0x2b3, 0x6b3, 0xbb, 0x2bb, 0x6bb] {
        let indices = rom
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (opcode(*d) == tag).then_some(i))
            .collect::<Vec<_>>();
        for index in [0, 1, 31, 32, 63] {
            let Site { id, row, slot } = loc[indices[index]];
            let z = hint(&w.srel.tables[id], slot.z);
            for bit in [0, 31, 32, 63]
                .into_iter()
                .filter(|&i| i < slot.width as usize)
            {
                reject_bit(&w, id, row, z + bit);
            }
        }
    }
    Ok(())
}

#[test]
fn noncanonical_division_witnesses() {
    // Supply both halves of an internally consistent product and adjust
    // the result too. Only the strict bound and zero rule distinguish them.
    for f in [4, 5, 6, 7] {
        let (t, _) = single(decode(rtype(0x33, f, 1, 3, 1, 2)));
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
            put(0, 10, 64);
            put(64, d, 64);
            put(128, if f < 6 { q } else { r }, 64);
            let mut pos = 192;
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

/// Encoding and independent expected value of one test instruction.
struct Case {
    tag: u32,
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
                    tag: 0x33 | f << 7,
                    expected: logic(f, values[a as usize], values[b as usize]),
                });
            }
            for imm in [0u32, 0xfff, 0x7ff, 0x800, 0x555] {
                words.push(itype(0x13, f, 10, a, imm));
                let extended = ((imm << 20) as i32 >> 20) as u64;
                cases.push(Case {
                    tag: 0x13 | f << 7,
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
                    cases.push(Case { tag, expected });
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
        assert_eq!(operands[2], case.expected, "{:x}", case.tag);
    }
    (code, n, setup, cases)
}

#[test]
fn logic_and_constant_shift_traces_are_accepted() {
    let (code, n, _, _) = logic_and_shift_program();
    let (w, _, _) = accepted("logic", &code, n);
    assert_eq!(
        w.srel
            .tables
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>(),
        ["retire", "alu_step", "exit"]
    );
    assert!(w.srel.shout_roms.is_empty());
    locally_valid(&w, &w.streams());
}

#[test]
fn logic_and_constant_shift_results_are_bound() {
    let (code, n, setup, cases) = logic_and_shift_program();
    let (_, tr, rom) = run(&code, n).unwrap();
    let mut tags = std::collections::BTreeSet::new();
    for (index, case) in cases.iter().enumerate().rev() {
        let cycle = setup + index;
        let d = rom[cycle];
        let (t, links, slot) = isolated(d);
        let [x, y, _] = tr.operands[cycle];
        let h: Vec<_> = slot
            .read
            .into_iter()
            .zip([x, y])
            .filter(|(w, _)| *w != 0)
            .flat_map(|(_, v)| (0..64).map(move |i| v >> i & 1 != 0))
            .collect();
        assert!(links.is_empty());
        let mut row = t.checked_row(&[], &h).unwrap();
        let bits = slot.result.unwrap();
        assert_eq!(
            bits.iter()
                .rev()
                .fold(0u64, |v, &w| (v << 1) | u64::from(row[w as usize])),
            case.expected
        );
        if matches!(d.f, 1 | 5) {
            assert_eq!(t.num_wires, 4 + 64);
        }
        for i in [0, 1, 30, 31, 32, 33, 62, 63] {
            let dst = bits[i] as usize;
            if dst < 4 + h.len() {
                continue;
            } // aliases are tied by the exit copy
            row[dst] ^= true;
            assert!(!t.check_assignment(&row));
            row[dst] ^= true;
        }
        if !tags.insert(case.tag) {
            continue;
        }
        let forged = substituted("logic", &code, cycle + 1, case.expected ^ (1 << 63)).unwrap();
        locally_valid(&forged, &forged.streams());
        assert!(matches!(
            prove(&forged.srel, &forged.statement, &forged.streams()),
            Err(ProveError::Sumcheck)
        ));
        assert!(accepts(
            without_link(&forged.srel, exit_bit(&forged, 8 * (40 + 8 * 10) + 63)),
            &forged.statement,
            &forged.streams()
        ));
    }
    assert_eq!(tags.len(), 12);
}

#[test]
fn constant_shift_kernel_checks_its_amount() {
    // The amount is now hardwired in the slot selected by the ROM PC.
    for tag in [0x093, 0x293, 0x693, 0x09b, 0x29b, 0x69b] {
        let d = decode(itype(tag & 127, tag >> 7 & 7, 2, 1, tag & 1024 | 5));
        let (t, links, slot) = isolated(d);
        assert_eq!(t.constraints.len(), 2); // only the scratch reset
        assert_eq!(t.num_hints, 64);
        assert!(links.is_empty());
        let x = 0x8123_4567_89ab_cdefu64;
        for s in [5, 4, 6, 37] {
            if tag & 8 != 0 && s >= 32 {
                continue;
            }
            let z = match tag {
                0x093 => x << s,
                0x293 => x >> s,
                0x693 => (x as i64 >> s) as u64,
                0x09b => ((x as u32) << s) as i32 as u64,
                0x29b => (x as u32 >> s) as i32 as u64,
                _ => (x as i32 >> s) as u64,
            };
            let h = [x]
                .into_iter()
                .flat_map(|v| (0..64).map(move |b| v >> b & 1 != 0))
                .collect::<Vec<_>>();
            assert_eq!(
                {
                    let r = t.checked_row(&[], &h).unwrap();
                    slot.result
                        .unwrap()
                        .into_iter()
                        .enumerate()
                        .all(|(j, w)| r[w as usize] == (z >> j & 1 != 0))
                },
                s == 5,
                "{tag:x} {s}"
            );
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
    let code = program(&words);
    let loc = sites(&code, n);
    let rom = decode_image(&code)?;
    for (tag, index, bit) in [(0x6b3, 63, 63), (0xab3, 0, 7), (0x1a3, 0, 0)] {
        let cycle = rom
            .iter()
            .enumerate()
            .filter(|(_, d)| opcode(**d) == tag)
            .nth(index)
            .unwrap()
            .0;
        let Site { id, row, slot } = loc[cycle];
        let wire = if tag == 0x1a3 { slot.aux } else { slot.z + bit };
        reject_bit(&vm, id, row, hint(&vm.srel.tables[id], wire));
    }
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

#[test]
fn partial_block_and_ram_address_are_bound() -> Result<()> {
    // Execute the back edge twice, then stop after the ADDI. There is
    // no subsequent clock read to expose an extra instruction at the end.
    let code = program(&[0x00100093, 0x00108093, 0xffdff06f, 0x73]);
    let w = build("partial", &code, 6)?;
    assert_eq!(w.streams[0].total_rows(), 4);
    let hw = w.srel.hotwire.as_ref().unwrap();
    let (_, _, pc, _) = &hw.regions[0];
    let len = pc[0] + pc.len() as u32;
    let length_pin = hw
        .bindings
        .iter()
        .position(|link| {
            matches!(link,
        WireLink::Pin(Port(0,3,w),6,1) if *w==pc[0])
        })
        .unwrap();
    let changed = Patched::hints(
        w.streams[0].as_ref(),
        3,
        hint(&w.srel.tables[0], len),
        &[true],
    );
    let mut streams = w.streams();
    streams[0] = &changed;
    locally_valid(&w, &streams);
    assert!(matches!(
        prove(&w.srel, &w.statement, &streams),
        Err(ProveError::Sumcheck)
    ));
    assert!(accepts(
        without_link(&w.srel, length_pin),
        &w.statement,
        &streams
    ));

    // A load of zero at address zero. Swap the two wires of the first
    // address pair to read a different zero cell, preserving one-hotness.
    let code = program(&[itype(3, 3, 1, 0, 0), 0x73]);
    let w = build("load", &code, 1)?;
    let changed = Patched::hints(w.streams[1].as_ref(), 0, 0, &[false, true]);
    let mut streams = w.streams();
    streams[1] = &changed;
    locally_valid(&w, &streams);
    let address_edge = w
        .srel
        .hotwire
        .as_ref()
        .unwrap()
        .bindings
        .iter()
        .position(|link| matches!(link, WireLink::Copy(_, Port(1, 0, 3), 1)))
        .unwrap();
    assert!(matches!(
        prove(&w.srel, &w.statement, &streams),
        Err(ProveError::Sumcheck)
    ));
    assert!(accepts(
        without_link(&w.srel, address_edge),
        &w.statement,
        &streams
    ));
    Ok(())
}

#[test]
fn compact_dynamic_traces() -> Result<()> {
    for (guest, n) in [
        ("sha256", 8192),
        ("sha256", 65536),
        ("chacha20", 8192),
        ("chacha20", 65536),
        ("ipv4", 8192),
        ("ipv4", 65536),
        ("mul_chain50", 8192),
        ("mul_chain88", 8192),
        ("mul_chain50", 65536),
        ("mul_chain88", 65536),
        ("ram_pointer_chase", 131072),
    ] {
        let w = execute(guest, n)?;
        let mut bits = 0;
        let mut padded = 0;
        for (t, s) in w.srel.tables.iter().zip(w.streams()) {
            let count = s.total_rows() as usize;
            bits += count * t.num_wires as usize;
            padded += count.next_multiple_of(128) * t.num_wires as usize;
            assert!(matches!(
                t.name.as_str(),
                "retire" | "alu_step" | "alu_sparse" | "ram" | "exit"
            ));
        }
        let routes = w.srel.hotwire.as_ref().unwrap().bindings.len();
        eprintln!(
            "{guest} {n}: {:.2} bits/instruction, {:.2} with K=128 padding, {} tables, {routes} bindings",
            bits as f64 / n as f64,
            padded as f64 / n as f64,
            w.srel.tables.len()
        );
        let bound = match (guest, n) {
            ("sha256" | "chacha20" | "ipv4", 65536) => 35,
            _ => 100,
        };
        assert!(bits < bound * n, "{guest} {bits} bits for {n} retirements");
        assert!(padded <= 400 * n);
        assert!(w.srel.tables.len() <= 5);
        assert!(w
            .srel
            .twist_memories
            .iter()
            .all(|m| !m.name.starts_with("register")));
        let alu = table_id(&w, "alu_step");
        for i in [
            0,
            w.streams[alu].total_rows() / 2,
            w.streams[alu].total_rows() - 1,
        ] {
            crate::tests::check_row(&w, alu, i);
        }
    }
    Ok(())
}

#[test]
fn loop_invariant_products_and_divisors() -> Result<()> {
    let code = image("mul_chain50")?;
    let (w, _, _) = accepted("mul_chain50", code, 512);
    let loc = sites(code, 512);
    for tag in [0x833, 0x9b3, 0xab3] {
        let Site { id, row, slot } = loc[last_cycle(code, 512, tag)?.0];
        let t = &w.srel.tables[id];
        let c = slot.factor.unwrap();
        let aux = hint(t, slot.aux);
        let carry = aux
            + match tag {
                0x833 => 0,
                0xab3 => 2 * (64 - c.leading_zeros() as usize),
                _ => 64,
            };
        let last = carry
            + (32 - c.count_ones().leading_zeros()) as usize * if tag == 0x9b3 { 3 } else { 2 }
            - 1;
        for bit in [hint(t, slot.z), hint(t, slot.z) + 63, aux, carry, last] {
            reject_bit(&w, id, row, bit);
        }
    }
    Ok(())
}

#[test]
fn lane_alignment_and_partial_rom_word() {
    for store in [false, true] {
        for f in 0..if store { 4 } else { 7 } {
            let log = f & 3;
            let d = decode(if store {
                2 << 20 | 1 << 15 | f << 12 | 0x23
            } else {
                itype(3, f, 3, 1, 0)
            });
            let (t, links, s) = isolated(d);
            assert!(links.is_empty());
            for x in (START - 8..START + 24).chain([0, (1 << 22) - 8]) {
                let mut buf = [0; 8];
                let mut out = Row {
                    data: &mut buf,
                    pos: 0,
                };
                out.put(x, 64);
                out.put(0, if store { 64 } else { 8 << log });
                LAYOUT.emit_access(&mut out, s, d, x);
                assert_eq!(out.pos, t.num_hints as usize);
                let h: Vec<_> = (0..t.num_hints as usize)
                    .map(|i| buf[i / 64] >> (i % 64) & 1 != 0)
                    .collect();
                assert_eq!(t.checked_row(&[], &h).is_some(), x % (1 << log) == 0);
            }
        }
    }
    // The writable half of the final cell is visible to LD together
    // with the low four immutable bytes. The image is 20 bytes long.
    let code = program(&[0x000100b7, 0x02a00113, 0x0020aa23, 0x0100b183, 0x12345678]);
    let (w, _, _) = accepted("tail", &code, 4);
    assert_eq!(&w.statement[64..72], &0x0000002a12345678u64.to_le_bytes());
    assert_eq!(w.streams[1].total_rows(), 1 + 2 + 4);
}

#[test]
fn live_register_source_is_bound_across_a_jump() -> Result<()> {
    // x1 = 1, JAL x0,+4, x2 = x1+1. Change the incoming x1 and both
    // public results consistently. The initial write remains unchanged.
    let code = program(&[0x00100093, 0x0040006f, 0x00108113, 0x73]);
    let (mut state, mut trace, rom) = run(&code, 3)?;
    trace.operands[2][0] = 3;
    trace.operands[2][2] = 4;
    state.regs[1] = 3;
    state.regs[2] = 4;
    let forged = witness("register", &code, state, trace, rom)?;
    let loc = sites(&code, 3);
    let src = Port(
        loc[0].id as u16,
        loc[0].row as u32,
        loc[0].slot.result.unwrap()[1],
    );
    let dst = Port(loc[2].id as u16, loc[2].row as u32, loc[2].slot.read[0] + 1);
    let index = forged
        .srel
        .hotwire
        .as_ref()
        .unwrap()
        .bindings
        .iter()
        .position(|&b| b == WireLink::Copy(src, dst, 1))
        .unwrap();
    let streams = forged.streams();
    locally_valid(&forged, &streams);
    assert!(matches!(
        prove(&forged.srel, &forged.statement, &streams),
        Err(ProveError::Sumcheck)
    ));
    assert!(accepts(
        without_link(&forged.srel, index),
        &forged.statement,
        &streams
    ));
    Ok(())
}

// A new address expression can share an origin across SP updates.
// An unknown base must invalidate it even when the concrete values agree.
#[test]
fn stack_aliases_and_dead_subword_stores() -> Result<()> {
    let store = |a: u32, b: u32, f: u32, off: u32| b << 20 | a << 15 | f << 12 | off << 7 | 0x23;
    let code = program(&[
        0x00300137, // sp = public output area
        itype(0x13, 0, 1, 0, 0xff1),
        store(2, 1, 2, 0),
        store(2, 1, 2, 4),
        store(2, 0, 2, 0), // kills only the first low word
        itype(0x13, 0, 2, 2, 8),
        itype(3, 2, 3, 2, 0xffc), // signed and unsigned views of the same word
        itype(3, 6, 4, 2, 0xffc),
        itype(3, 3, 5, 2, 0xff8), // mixed lanes need a complete RAM read
        itype(3, 4, 6, 2, 0xffc), // byte from the low end of the same word
        0x73,
    ]);
    let loc = sites(&code, 10);
    assert_eq!(loc[2].slot.access, memory::Access::Dead);
    for i in [6, 7, 9] {
        assert_eq!(loc[i].slot.access, memory::Access::Forward(3));
        assert_eq!((loc[i].slot.z, loc[i].slot.aux), (0, 0));
    }
    let (w, _, _) = accepted("stack", &code, 10);
    assert_eq!(w.streams[1].total_rows(), 3 + 4);
    for (r, v) in [
        (3, (-15i64) as u64),
        (4, 0xfffffff1),
        (5, 0xfffffff100000000),
        (6, 0xf1),
    ] {
        assert_eq!(&w.statement[40 + 8 * r..48 + 8 * r], &v.to_le_bytes());
    }
    let alias = program(&[
        0x00300137,
        itype(0x13, 0, 1, 0, 7),
        rtype(0x33, 6, 0, 3, 2, 0),
        store(2, 1, 3, 0),
        store(3, 0, 0, 0),
        itype(3, 3, 4, 2, 0),
        0x73,
    ]);
    let loc = sites(&alias, 6);
    assert_eq!(loc[5].slot.access, memory::Access::Ram);
    let (w, _, _) = accepted("alias", &alias, 6);
    assert_eq!(w.streams[1].total_rows(), 3 + 4);
    assert_eq!(&w.statement[72..80], &[0; 8]);
    Ok(())
}

#[test]
fn indexed_image_reads_and_value_tamper() -> Result<()> {
    // Read five consecutive u32s with a single recurring LWU port.
    let code = program(&[
        0x000100b7,
        itype(0x13, 0, 1, 1, 24),
        itype(3, 6, 2, 1, 0),
        itype(0x13, 0, 1, 1, 4),
        0xff9ff06f,
        0x73,
        0x89abcdef,
        0x01234567,
        0xfedcba98,
        0,
        17,
        42,
    ]);
    let (w, vk, mut receipt) = accepted("image", &code, 17);
    assert!(w.srel.tables.iter().all(|t| t.name != "ram"));
    let [rom] = &w.srel.shout_roms[..] else {
        panic!("one indexed load")
    };
    assert_eq!(
        rom.value_cols[0],
        [0x89abcdef, 0x01234567, 0xfedcba98, 0, 17, 42, 0, 0]
    );
    assert_eq!(rom.value_cols[1], [1, 1, 1, 1, 1, 1, 0, 0]);
    assert_eq!(w.srel.encode(), execute_image(&code, 17)?.srel.encode());
    assert!(image_verifier(&code, 17, &w.statement, &receipt)?.verify(&w.statement, &receipt));
    // The first load is overwritten. Its only consumer is the ROM tie.
    let site = sites(&code, 17)[2];
    let bit = hint(&w.srel.tables[site.id], site.slot.z);
    let changed = Patched::hints(w.streams[site.id].as_ref(), site.row as u64, bit, &[false]);
    let mut streams = w.streams();
    streams[site.id] = &changed;
    locally_valid(&w, &streams);
    assert!(prove(&w.srel, &w.statement, &streams).is_err());
    let mut altered = w.srel.clone();
    altered.shout_roms[0].value_cols[0][0] ^= 1;
    assert!(accepts(altered, &w.statement, &streams));
    let last = receipt.len() - 1;
    receipt[last] ^= 1;
    assert!(!vk.verify(&w.statement, &receipt));
    Ok(())
}

#[test]
fn high_addresses_use_all_pointer_bits() -> Result<()> {
    let code = program(&[
        itype(0x13, 0, 1, 0, 1),
        itype(0x13, 1, 1, 1, 63),
        itype(0x13, 0, 2, 0, 123),
        0x0020b023,
        0x0040006f,
        itype(3, 3, 3, 1, 0),
        itype(3, 3, 4, 0, 0),
        0x73,
    ]);
    let (w, _, _) = accepted("high", &code, 7);
    assert_eq!(w.statement[64], 123);
    assert_eq!(w.statement[72], 0);
    let site = sites(&code, 7)[5];
    assert_eq!(site.slot.address_bits, 61);
    reject_bit(
        &w,
        site.id,
        site.row,
        hint(&w.srel.tables[site.id], site.slot.aux) + 60,
    );
    Ok(())
}

#[test]
fn independent_guest_outputs() -> Result<()> {
    // Stop immediately after the first complete output, independently
    // of the compiler's choice of instruction scheduling.
    for (name, words) in [
        (
            "chacha20",
            &[
                0xade0b876u32,
                0x903df1a0,
                0xe56a5d40,
                0x28bd8653,
                0xb819d2bd,
                0x1aed8da0,
                0xccef36a8,
                0xc70d778b,
            ][..],
        ),
        ("ipv4", &[0xb861, 95, 0xc0a80001, 0xc0a800c7][..]),
    ] {
        let code = image(name)?;
        let (_, t, rom) = run(code, 4096)?;
        let mut seen = 0;
        let n = t
            .mem
            .iter()
            .find_map(|&(cycle, _, _, _)| {
                let d = rom[t.pc[cycle as usize] as usize];
                let a = t.operands[cycle as usize][0].wrapping_add(d.imm);
                if d.op == 0x23 && (0x300000..0x300000 + 4 * words.len() as u64).contains(&a) {
                    seen |= 1usize << ((a - 0x300000) / 4);
                }
                (seen == (1 << words.len()) - 1).then_some(cycle as usize + 1)
            })
            .unwrap();
        let w = execute_image(code, n)?;
        for (j, x) in words.iter().enumerate() {
            assert_eq!(
                &w.statement[296 + 4 * j..300 + 4 * j],
                &x.to_le_bytes(),
                "{name} word {j}"
            );
        }
        locally_valid(&w, &w.streams());
    }
    Ok(())
}

#[test]
fn block_fuses_only_observable_prefixes() {
    for f in [0, 4] {
        // Four live-in registers, one overwritten accumulator, then
        // SEXT.W. The upper 32 bits are never observed, even on XLEN ops.
        let words = [
            rtype(0x33, f, 0, 7, 1, 2),
            rtype(0x33, f, 0, 7, 7, 3),
            rtype(0x33, f, 0, 7, 7, 4),
            itype(0x1b, 0, 7, 7, 0),
        ];
        let rom: Vec<_> = words.map(decode).into();
        let trace = Trace {
            pc: vec![0, 1, 2, 3],
            mem: vec![],
            operands: vec![[0; 3]; 4],
        };
        let mut data = Data::new(trace, rom, 4);
        for l in &mut data.live {
            l.read = [64; 2];
        }
        let insns: Vec<_> = data
            .rom
            .iter()
            .enumerate()
            .map(|(i, &d)| (i, d, None))
            .collect();
        let mut t = table("alu", 0);
        kernel::begin(&mut t);
        let slots = LAYOUT.block(
            &mut t,
            0,
            &mut vec![],
            &mut vec![],
            &[],
            &data,
            &[(0, 0)],
            &insns,
        );
        assert_eq!(t.num_hints, 256);
        assert_eq!(t.num_wires - 260, if f == 0 { 34 } else { 32 * 3 });
        assert!(slots[..3].iter().all(|s| s.result.is_none()));
        assert!(t.constraints.iter().all(|r| r.is_linear()));
        kernel::finish(&mut t);
        let out = slots[3].result.unwrap();
        for xs in [
            [!0u64, 1, 2, 3],
            [0x8182_8384, !0, 0x7fff_ffff, 0xfedc_ba98],
            [!0; 4],
        ] {
            let hints: Vec<_> = xs
                .into_iter()
                .flat_map(|x| (0..64).map(move |i| x >> i & 1 == 1))
                .collect();
            let row = t.checked_row(&[], &hints).unwrap();
            let expected = xs
                .into_iter()
                .fold(0u64, |a, b| if f == 0 { a.wrapping_add(b) } else { a ^ b })
                as i32 as u64;
            assert_eq!(
                out.iter()
                    .rev()
                    .fold(0u64, |a, &w| 2 * a + u64::from(row[w as usize])),
                expected
            );
        }
    }
}

#[test]
fn image_lane_aliases_need_no_value_hints() {
    // Five visited u32s, lookup result 0xffffff00 | index. The last two
    // padded entries and the sixth, unvisited word must be handled too.
    let code = program(&[
        0x000100b7,
        itype(0x13, 0, 1, 1, 24),
        itype(3, 6, 2, 1, 0),
        itype(0x13, 0, 1, 1, 4),
        0xff9ff06f,
        0x73,
        0xffffff00,
        0xffffff01,
        0xffffff02,
        0xffffff03,
        0xffffff04,
        0xffffff05,
    ]);
    let (w, _, _) = accepted("affine", &code, 17);
    let s = sites(&code, 17)[2].slot;
    assert_eq!((s.z, s.width), (0, 0));
    assert_eq!(
        w.srel.shout_roms[0].value_cols,
        [vec![1, 1, 1, 1, 1, 1, 0, 0]]
    );
    assert_eq!(&w.statement[56..64], &0xffffff04u64.to_le_bytes());
}
