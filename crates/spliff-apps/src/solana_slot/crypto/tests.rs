use super::*;
use rayon::prelude::*;

fn hex<const N: usize>(s: &str) -> [u8; N] {
    assert_eq!(s.len(), 2 * N);
    std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
}

fn slot_leaders_and_sha512() -> Result<()> {
    use sha2::{Digest as _, Sha512};
    let a = ed::leader(482653434)?;
    assert_eq!(
        a,
        hex("3ef0d451c510a0c28bdb1806caf8369009c54d09f0dd30afbc0d2799c2651f01")
    );
    assert_eq!(ed::leader(482658242)?, ed::leader(482658243)?);
    assert_eq!(
        ed::leader(482658242)?,
        hex("c15f6693d20b13c95a2b74375c50f373134691ce757ef910337d63544626dd4f")
    );
    let l = (Nat::from(1u8) << 252usize) + Nat::from(27742317777372353535851937790883648493u128);
    let t = sha::leader(&a, &l);
    assert_eq!((t.num_wires, t.constraints.len()), (49_449, 33_304));
    assert!(t
        .constraints
        .iter()
        .all(|r| r.mul_pair.is_none() && r.folded_headroom_ok(1024)));
    assert!(t
        .forward_schedule
        .iter()
        .all(|op| !matches!(op, BitSliceOp::And { .. })));
    let input = [0x42u8; 32];
    let expected = Sha512::new()
        .chain_update(input)
        .chain_update(a)
        .chain_update(input)
        .finalize();
    let bits = |b: &[u8]| {
        b.iter()
            .flat_map(|v| (0..8).map(move |i| v >> i & 1 != 0))
            .collect::<Vec<_>>()
    };
    let mut data = [input.as_slice(), &le(&(&l - 1u8), 32), &input].concat();
    let mut row = t.checked_row(&bits(&data), &[]).unwrap();
    let digest = sha::DIGEST as usize;
    assert_eq!(row[digest..digest + 512], bits(&expected));
    let overflow = t
        .forward_schedule
        .iter()
        .find_map(|op| match op {
            BitSliceOp::SkipAdd {
                dst_lo,
                dst_hi,
                inputs,
            } if inputs[4] != 0 && dst_lo + 1 == *dst_hi => Some(*dst_lo as usize - 1),
            _ => None,
        })
        .unwrap();
    for bit in (digest..digest + 512)
        .step_by(21)
        .chain(overflow..overflow + 3)
    {
        row[bit] ^= true;
        assert!(!t.check_assignment(&row));
        row[bit] ^= true;
    }
    data[32..64].copy_from_slice(&le(&l, 32));
    assert!(t.checked_row(&bits(&data), &[]).is_none());
    Ok(())
}

#[test]
fn constant_carry_runs_bind_the_modulus_boundary() {
    use ark_ff::{BigInteger, PrimeField};
    for (p, width) in [
        ((Nat::from(1u8) << 255usize) - 19u8, 256),
        (
            (Nat::from(1u8) << 252usize) + Nat::from(27742317777372353535851937790883648493u128),
            256,
        ),
        (
            Nat::from_bytes_le(&ark_bls12_381::Fq::MODULUS.to_bytes_le()),
            384,
        ),
    ] {
        let mut t = table("canonical", width);
        canonical(&mut t, 2, width, &p);
        for x in [
            Nat::default(),
            &p - 1u8,
            p.clone(),
            &p + 1u8,
            (Nat::from(1u8) << width as usize) - 1u8,
        ] {
            let bits: Vec<_> = (0..width).map(|i| x.bit(i.into())).collect();
            assert_eq!(t.check_forward_satisfies_matrix(&[], &bits), x < p);
        }
        let mut row = t.checked_row(&[], &vec![false; width as usize]).unwrap();
        for i in 2 + width as usize..row.len() {
            row[i] ^= true;
            assert!(!t.check_assignment(&row), "carry {i}");
            row[i] ^= true;
        }
    }
}

// The matrix constrains the digit sums and the carry chain. Product links
// bind each individual hint to its operands on every row of the table.
fn products_hold(row: &[bool], links: &[WireLink]) -> bool {
    let read = |wire: u32, bits: u8| {
        (0..bits).fold(0u64, |v, i| {
            v | (u64::from(row[wire as usize + i as usize]) << i)
        })
    };
    links.iter().all(|&link| {
        let WireLink::Product {
            a,
            b,
            out,
            a_bits,
            b_bits,
            ..
        } = link
        else {
            unreachable!()
        };
        read(a, a_bits) * read(b, b_bits) == read(out, a_bits + b_bits)
    })
}

fn product_links(c: &Circuit, id: u16) -> Vec<WireLink> {
    c.edges
        .borrow()
        .iter()
        .copied()
        .filter(|e| matches!(e, WireLink::Product {table, ..} if *table == id))
        .collect()
}

fn expanded_row(batch: &Batch, index: usize) -> Vec<u64> {
    let src = &batch.rows[index * batch.stride()..][..batch.stride()];
    let Some(plan) = &batch.equation else {
        return src.to_vec();
    };
    let mut data = vec![0; batch.spec.num_hints.div_ceil(64) as usize];
    plan.expand(
        &mut plan.scratch(),
        src,
        &mut Row {
            data: &mut data,
            pos: 0,
        },
    );
    data
}

fn checked_arithmetic(batch: &Batch, index: usize, links: &[WireLink]) -> Vec<bool> {
    let t = &batch.spec;
    let src = expanded_row(batch, index);
    let hints: Vec<_> = (0..t.num_hints as usize)
        .map(|i| src[i / 64] >> (i % 64) & 1 != 0)
        .collect();
    let row = t
        .checked_row(&[], &hints)
        .unwrap_or_else(|| panic!("{} row {index}", t.name));
    assert!(products_hold(&row, links));
    row
}

#[test]
fn slot_primitive_rows_reject_tampering() -> Result<()> {
    use ark_ff::{BigInteger, PrimeField};
    let bls = Nat::from_bytes_le(&ark_bls12_381::Fq::MODULUS.to_bytes_le());
    for (p, n) in [((Nat::from(1u8) << 255usize) - 19u8, 32), (bls, 48)] {
        let mut w = Witness::new("arithmetic", &[]);
        let c = Circuit::new(&w);
        let f = Field::new(&c, if n == 32 { "ed" } else { "bls" }, p, n);
        let width = n * 8;
        let x = f.var(&f.p - 1u8);
        let y = x.sq();
        assert_eq!(y.val(), Nat::from(1u8));
        let z = x * f.k(1);
        assert_eq!(z.val(), x.val());
        assert_eq!(z.port.1, 1);
        let mul = y.port.0;
        let links = product_links(&c, mul);
        assert_eq!(links.len(), if n == 32 { 43 } else { 77 });
        let [real, cross] = F::pair([f.k(2), x], [f.k(3), x], n == 48);
        assert_eq!(real.val(), Nat::from(if n == 48 { 5u8 } else { 7u8 }));
        assert_eq!(cross.val(), &f.p - 5u8);
        let pair = real.port.0;
        let pair_links = product_links(&c, pair);
        assert_eq!(pair_links.len(), links.len() * 3);
        let [a, b] = F::pair([x, x], [x, x], n == 48);
        assert_eq!(a.val(), Nat::from(if n == 48 { 0u8 } else { 2u8 }));
        assert_eq!(b.val(), Nat::from(2u8));
        let doubled = x.twice();
        assert_eq!(doubled.val(), &f.p - 2u8);
        (doubled - x).eq(x);
        let (wide, residue) = f.reduce(&[255; 64]);
        assert_eq!(residue.val(), Nat::from_bytes_le(&[255; 64]) % &f.p);
        {
            let batches = c.batches.borrow();
            for (id, links) in [(mul, &links), (pair, &pair_links)] {
                let batch = &batches[id as usize];
                let t = &batch.spec;
                eprintln!(
                    "{}: {} wires, {} products",
                    t.name,
                    t.num_wires,
                    links.len()
                );
                let limit = match (n, id == pair) {
                    (32, false) => 5_700,
                    (32, true) => 16_000,
                    (48, false) => 10_000,
                    _ => 28_300,
                };
                assert!(t.num_wires <= limit);
                assert!(t
                    .constraints
                    .iter()
                    .all(|r| r.is_linear() && r.folded_headroom_ok(1024)));
                let mut row = checked_arithmetic(batch, 0, links);
                let fields = if id == pair { 10 } else { 4 };
                for j in (0..=fields).map(|i| 2 + i * width).chain([row.len() - 1]) {
                    row[j] ^= true;
                    assert!(!t.check_assignment(&row) || !products_hold(&row, links));
                    row[j] ^= true;
                }
                let mut row = checked_arithmetic(batch, 1, links);
                if id == mul {
                    // All-zero products, quotient, residue and carries
                    // preserve the matrix for x * 1. Only the links reject.
                    row[2 + 2 * width..2 + 3 * width].fill(false);
                    let mut last = 0;
                    for &link in links {
                        let WireLink::Product {
                            out,
                            a_bits,
                            b_bits,
                            ..
                        } = link
                        else {
                            unreachable!()
                        };
                        let end = out as usize + usize::from(a_bits + b_bits);
                        row[out as usize..end].fill(false);
                        last = last.max(end);
                    }
                    row[last..].fill(false);
                    assert!(t.check_assignment(&row));
                    assert!(!products_hold(&row, links));
                }
            }
            for id in [wide.0, doubled.port.0, x.port.0] {
                let batch = &batches[id as usize];
                for i in 0..batch.len() {
                    checked_arithmetic(batch, i, &[]);
                }
            }
        }
        for i in 2..129 {
            let _ = x * f.k(i);
        }
        drop(f);
        let batch = c.batches.borrow_mut().swap_remove(mul as usize);
        assert!(batch.stride() * 4 < batch.spec.num_hints.div_ceil(64) as usize);
        let data: Vec<_> = (0..batch.len())
            .flat_map(|i| expanded_row(&batch, i))
            .flat_map(u64::to_le_bytes)
            .collect();
        let bits = batch.spec.num_hints as usize;
        let stride = bits.div_ceil(64) * 8;
        let reference = Inputs {
            rows: 129,
            width: bits,
            write: |i: usize, row: &mut Row<'_>| {
                let src = &data[i * stride..];
                row.bytes(&src[..bits / 8]);
                row.put(u64::from(src[bits / 8]), bits % 8);
            },
        };
        assert_eq!(c.error.get(), None);
        // Replay the same hints through the row writer and the sliced stream.
        let mut actual = vec![!0; bits * 4];
        let mut expected = vec![0; actual.len()];
        batch.emit(&mut w);
        for (start, count) in [(0, 128), (47, 65), (63, 33), (128, 1)] {
            let measure = |source: &dyn TableInputStream, dst: &mut [u32]| {
                let mut times = [std::time::Duration::ZERO; 5];
                for elapsed in &mut times {
                    let begin = std::time::Instant::now();
                    source.fill_batch(start, count, &mut [], dst);
                    *elapsed = begin.elapsed();
                }
                times.sort_unstable();
                times[2]
            };
            let scalar = measure(&reference, &mut expected);
            let packed = measure(w.streams[0].as_ref(), &mut actual);
            assert!(actual == expected);
            if start == 0 {
                eprintln!("{width} bits, 128 rows: {scalar:?} row writer, {packed:?} sliced");
            }
        }
    }
    slot_leaders_and_sha512()?;
    let c = Circuit::new(&Witness::new("leader", &[]));
    ed::prove(&c, 482658242, &[fixture_leader()])?;
    assert_eq!(c.error.get(), None);
    assert!(field_edges(&c, "ed25519_", 256));
    let batches = c.batches.borrow();
    let wires: usize = batches
        .iter()
        .map(|b| b.len() * b.spec.num_wires as usize)
        .sum();
    eprintln!(
        "Ed25519 leader: {wires} wires, {} bindings",
        c.edges.borrow().len()
    );
    let lookup = c.table_id("ed25519_straus");
    let rom: Vec<_> = c
        .edges
        .borrow()
        .iter()
        .copied()
        .filter(|e| matches!(e, WireLink::Rom(..)))
        .collect();
    for i in 0..64 {
        let mut row = checked_arithmetic(&batches[lookup as usize], i, &[]);
        assert!(roms_hold(&row, &c.roms.borrow(), &rom));
        row[514] ^= true;
        assert!(!roms_hold(&row, &c.roms.borrow(), &rom));
    }
    journal_links()
}

fn journal_links() -> Result<()> {
    let mut w = Witness::new("lattice", &[]);
    let initial = std::array::from_fn(|i| if i % 2 == 0 { 0 } else { u16::MAX });
    let mut j = journal::Journal::new(&w, initial);
    let mut blocks = vec![];
    let key = [0x31; 32];
    let neg = xof(&key, &mut blocks);
    let pos = xof(&[&[1u8][..], &key].concat(), &mut blocks);
    // Exercise a complete group, its link to a partial group and padding.
    for _ in 0..7 {
        j.record(&blocks, 0..32, 32..64, &key, &neg, &pos)?;
    }
    j.emit(&mut w, blocks)?;
    let id = 0;
    let t = &w.srel.tables[id];
    assert_eq!(t.num_wires, 7298);
    assert!(t.constraints.iter().all(|r| r.is_linear()));
    let mut rows: Rows = w
        .streams
        .iter()
        .enumerate()
        .map(|(id, stream)| {
            (0..stream.total_rows())
                .map(|i| crate::tests::check_row(&w, id, i))
                .collect()
        })
        .collect();
    let links: Vec<_> = w
        .srel
        .hotwire
        .as_ref()
        .unwrap()
        .bindings
        .iter()
        .copied()
        .flat_map(instances)
        .collect();
    assert!(links.iter().all(|&e| holds(&rows, e)));
    let row = &mut rows[id][32];
    let next = journal::NEXT as usize;
    row[next + 512] ^= true;
    assert!(!t.check_assignment(row));
    row[next + 512] ^= true;
    let bit = (0..512).find(|&i| !row[2 + i] && !row[next + i]).unwrap();
    row[2 + bit] = true;
    row[next + bit] = true;
    assert!(t.check_assignment(row));
    assert!(links.iter().any(|&e| !holds(&rows, e)));
    Ok(())
}

fn instances(edge: WireLink) -> impl Iterator<Item = WireLink> {
    (0..edge.repetitions()).map(move |i| edge.instance(i).unwrap())
}

// Keep only the prefixes addressed by fixed edges after checking each
// complete Boolean row. In particular no integer product is trusted here.
type Rows = Vec<Vec<Vec<bool>>>;
fn wires(rows: &Rows, Port(t, r, w): Port, n: usize) -> &[bool] {
    &rows[t as usize][r as usize][w as usize..w as usize + n]
}
fn holds(rows: &Rows, edge: WireLink) -> bool {
    match edge {
        WireLink::Copy(a, b, n) => wires(rows, a, n as usize) == wires(rows, b, n as usize),
        WireLink::Pin(a, n, v) => wires(rows, a, n as usize)
            .iter()
            .enumerate()
            .all(|(i, &b)| b == (v >> i & 1 != 0)),
        _ => unreachable!(),
    }
}

fn roms_hold(row: &[bool], shout_roms: &[spliff_core::ShoutRomSpec], links: &[WireLink]) -> bool {
    let read = |wire: u32, bits: u8| {
        (0..bits).fold(0u64, |v, i| {
            v | (u64::from(row[wire as usize + i as usize]) << i)
        })
    };
    links.iter().all(|&link| {
        let WireLink::Rom(rom_idx, col, wire, bits) = link else {
            unreachable!()
        };
        let rom = &shout_roms[rom_idx as usize];
        let mut addr = 0usize;
        let mut shift = 0u32;
        for ch in &rom.addr_chunks {
            let width = 1usize << ch.log_width;
            let pos = (0..width)
                .position(|i| row[ch.base_wire as usize + i])
                .unwrap();
            addr |= pos << shift;
            shift += u32::from(ch.log_width);
        }
        read(wire, bits) as i64 == rom.value_cols[col as usize][addr]
    })
}

#[test]
fn standalone_certificate_equations() -> Result<()> {
    let w = standalone::bls12_381_quorum(standalone::CERTIFICATE)?;
    let mut rows = crate::pq_sigs::evaluate_rows(&w);
    let mut products = vec![vec![]; rows.len()];
    let mut reads = vec![vec![]; rows.len()];
    let links = &w.srel.hotwire.as_ref().unwrap().bindings;
    for link in links.iter().copied().flat_map(instances) {
        match link {
            WireLink::Product { table, .. } => products[table as usize].push(link),
            WireLink::Rom(id, ..) => {
                let reader = w.srel.shout_roms[id as usize].reader_table;
                reads[reader as usize].push(link);
            }
            _ => assert!(holds(&rows, link), "{link:?}"),
        }
    }
    for (i, table) in rows.iter().enumerate() {
        assert!(table
            .par_iter()
            .all(|row| products_hold(row, &products[i])
                && roms_hold(row, &w.srel.shout_roms, &reads[i])));
    }
    let id = w
        .srel
        .tables
        .iter()
        .position(|t| t.name == "votor_certificate")
        .unwrap();
    let bytes: Vec<_> = rows[id][0][2..]
        .chunks_exact(8)
        .map(|bits| bits.iter().rev().fold(0u8, |x, &b| x * 2 + u8::from(b)))
        .collect();
    let cert = fixture_cert();
    assert_eq!(bytes[..43], cert.message());
    assert_eq!(bytes[43..139], cert.sig);
    assert!(reference(&cert, &bytes[..43], &bytes[139..]));
    // A changed sign flag passes the local domain checks but breaks the
    // link to the constrained upper-half bit of the G2 y coordinate.
    rows[id][0][2 + 43 * 8 + 5] ^= true;
    assert!(w.srel.tables[id].check_assignment(&rows[id][0]));
    assert!(links
        .iter()
        .copied()
        .flat_map(instances)
        .any(|link| matches!(link, WireLink::Copy(..)) && !holds(&rows, link)));
    Ok(())
}

fn check_crypto(w: &Witness, slot: u64) {
    let streams = w.streams();
    let counts: Vec<_> = streams.iter().map(|s| s.total_rows() as usize).collect();
    let (layout, shapes) =
        spliff_verify::b4_folded::bundle_layout(&w.srel, counts.clone(), &w.statement, false)
            .expect("linked B4 layout");
    spliff_verify::folded::FoldedLayout::with_shapes(&w.srel, &layout, Some(&shapes), 0)
        .expect("folded B4 layout");
    assert_eq!(SrelBundle::decode(&w.srel.encode()).as_ref(), Some(&w.srel));
    let table_id = |name: &str| w.srel.tables.iter().position(|t| t.name == name).unwrap();
    let ed = table_id("ed25519_leader");
    let cert = table_id("votor_certificate");
    let quorum = table_id("votor_quorum");
    let sha = w
        .srel
        .tables
        .iter()
        .rposition(|t| t.name == "sha256-weighted")
        .unwrap();
    assert_eq!(counts[ed], if slot == 482653434 { 24 } else { 58 });
    assert_eq!(counts[table_id("votor_bls_agg")], 644 / 4);
    let mut needed: Vec<Vec<usize>> = counts.iter().map(|&n| vec![0; n]).collect();
    let mut edges = vec![];
    let mut products = vec![vec![]; counts.len()];
    let mut roms = vec![vec![]; counts.len()];
    for edge in w
        .srel
        .hotwire
        .as_ref()
        .unwrap()
        .bindings
        .iter()
        .copied()
        .flat_map(instances)
    {
        let mut ours = false;
        edge.visit(&w.srel, |Port(t, _, _), _| {
            let name = &w.srel.tables[t as usize].name;
            ours |= name.starts_with("votor_") || name.starts_with("ed25519") || t as usize == sha;
        })
        .unwrap();
        if !ours {
            continue;
        }
        if let WireLink::Product { table, .. } = edge {
            products[table as usize].push(edge);
            continue;
        }
        if let WireLink::Rom(rom_idx, ..) = edge {
            let table = w.srel.shout_roms[rom_idx as usize].reader_table as usize;
            roms[table].push(edge);
            continue;
        }
        edge.visit(&w.srel, |Port(t, r, j), n| {
            let width = &mut needed[t as usize][r as usize];
            *width = (*width).max((j + n) as usize);
        })
        .unwrap();
        edges.push(edge);
    }
    let mut rows = Vec::new();
    let mut public = 0;
    for (id, t) in w.srel.tables.iter().enumerate() {
        let n = counts[id];
        let stream = streams[id];
        let pt = t.public_ties as usize;
        let pw = pt.div_ceil(32);
        let nh = t.num_hints as usize;
        if products[id].is_empty() && roms[id].is_empty() && needed[id].iter().all(|&v| v == 0) {
            rows.push(vec![]);
            public += n * pt;
            continue;
        }
        assert!(t.check_schedule());
        assert!(
            needed[id].iter().all(|&v| v != 0),
            "unlinked {} row",
            t.name
        );
        let chunks: Vec<_> = (0..n.div_ceil(64))
            .into_par_iter()
            .map(|group| {
                let first = group * 64;
                let count = (n - first).min(64);
                let stride = count.div_ceil(32);
                let mut p = vec![0; pw * count];
                let mut h = vec![0; nh * stride];
                stream.fill_batch(first as u64, count, &mut p, &mut h);
                (0..count)
                    .map(|i| {
                        let row = first + i;
                        let width = needed[id][row];
                        if width == 0 {
                            return vec![];
                        }
                        let pub_in: Vec<_> = (0..pt)
                            .map(|j| {
                                let b = p[i * pw + j / 32] >> (j % 32) & 1 != 0;
                                let pos = public + row * pt + j;
                                assert_eq!(b, w.statement[pos / 8] >> (pos % 8) & 1 != 0);
                                b
                            })
                            .collect();
                        let hints: Vec<_> = (0..nh)
                            .map(|j| h[j * stride + i / 32] >> (i % 32) & 1 != 0)
                            .collect();
                        let v = t
                            .checked_row(&pub_in, &hints)
                            .unwrap_or_else(|| panic!("{} row {row}", t.name));
                        assert!(products_hold(&v, &products[id]), "{} row {row}", t.name);
                        assert!(
                            roms_hold(&v, &w.srel.shout_roms, &roms[id]),
                            "{} row {row}",
                            t.name
                        );
                        v[..width].to_vec()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        rows.push(chunks.into_iter().flatten().collect());
        public += n * pt;
    }
    for &edge in &edges {
        assert!(holds(&rows, edge), "bad link {edge:?}");
    }
    let votes = &rows[quorum][0][2..646];
    assert_eq!(
        votes.iter().filter(|&&b| b).count(),
        if slot == 482653434 { 445 } else { 426 }
    );
    eprintln!(
        "{slot}: {} leaders, {} signers, {} links, {} Ed and {} BLS multiplication rows",
        counts[ed],
        votes.iter().filter(|&&b| b).count(),
        edges.len(),
        counts[table_id("ed25519_mul")],
        counts[table_id("votor_fp_mul")]
    );

    // Mutate public wires with the original, already verified witness.
    // Index only incident constraints so each FEC and rank is exercised.
    let mut incident: HashMap<(usize, usize), Vec<WireLink>> = HashMap::new();
    for &edge in &edges {
        edge.visit(&w.srel, |Port(t, r, _), _| {
            if [quorum, cert, ed].contains(&(t as usize)) {
                incident
                    .entry((t as usize, r as usize))
                    .or_default()
                    .push(edge);
            }
        })
        .unwrap();
    }
    let mut reject = |t: usize, r: usize, j: usize| {
        rows[t][r][2 + j] ^= true;
        assert!(
            incident[&(t, r)].iter().any(|&e| !holds(&rows, e)),
            "accepted mutation {t} {r} {j}"
        );
        rows[t][r][2 + j] ^= true;
    };
    for i in 0..counts[ed] {
        for j in [i % 256, 256 + i % 256, 512 + i % 256] {
            reject(ed, i, j);
        }
    }
    for i in 0..644 {
        reject(quorum, 0, i);
    }
    for i in 0..(96 + 48) * 8 {
        reject(cert, 0, 43 * 8 + i);
    }
}

#[test]
#[ignore = "requires SOLCAP_DIR with both mainnet slots"]
fn mainnet_crypto() -> Result<()> {
    let dir = std::env::var_os("SOLCAP_DIR").ok_or("missing SOLCAP_DIR")?;
    for slot in [482653434, 482658242] {
        let w = capture(Path::new(&dir), slot)?;
        check_crypto(&w, slot);
    }
    Ok(())
}

// Also regenerate *all* arithmetic for a changed public input. Check
// equality on the physical residue bits of the emitted Copy constraints,
// including the final equation, independently of the early capture error.
fn field_edges(c: &Circuit, prefix: &str, bits: u16) -> bool {
    let batches = c.batches.borrow();
    let read = |Port(t, r, w): Port| {
        let b = batches.get(t.checked_sub(c.first)? as usize)?;
        if !b.spec.name.starts_with(prefix) {
            return None;
        }
        let stride = b.stride();
        assert_eq!((w - 2) % 64, 0);
        let start = r as usize * stride + (w - 2) as usize / 64;
        Some(&b.rows[start..start + bits as usize / 64])
    };
    let mut seen = 0;
    for &e in c.edges.borrow().iter() {
        if let WireLink::Copy(a, b, n) = e {
            if n != bits {
                continue;
            }
            if let (Some(x), Some(y)) = (read(a), read(b)) {
                seen += 1;
                if x != y {
                    return false;
                }
            }
        }
    }
    assert!(seen > 100);
    true
}

#[test]
fn recomputed_edwards_equation() -> Result<()> {
    // First FEC of 482658242. Alter S without changing R or the message.
    let mut leader = fixture_leader();
    let mut expected = None;
    for valid in [true, false] {
        let c = Circuit::new(&Witness::new("leader", &[]));
        ed::prove(&c, 482658242, std::slice::from_ref(&leader))?;
        assert_eq!(field_edges(&c, "ed25519_", 256), valid);
        if let Some(prev) = expected.take() {
            assert!(prev == *c.edges.borrow());
        }
        expected = Some(c.edges.into_inner());
        leader.signature[32] ^= 1;
    }
    Ok(())
}

// Compare against the library's complete hash-to-curve and pairing path.
// Only the fixed registry decoder is shared with the relation compiler.
fn reference(cert: &Cert, msg: &[u8], aggregate: &[u8]) -> bool {
    use ark_bls12_381::{g2, Bls12_381, G1Affine, G1Projective, G2Affine, G2Projective};
    use ark_ec::{
        hashing::{curve_maps::wb::WBMap, map_to_curve_hasher::MapToCurveBasedHasher, HashToCurve},
        pairing::Pairing,
        AffineRepr, CurveGroup,
    };
    use ark_ff::field_hashers::DefaultFieldHasher;
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
    type Hasher =
        MapToCurveBasedHasher<G2Projective, DefaultFieldHasher<sha2::Sha256>, WBMap<g2::Config>>;
    let mut pk = G1Projective::default();
    for ((_, key), selected) in registry().into_iter().zip(cert.selected) {
        if selected {
            pk += G1Affine::deserialize_compressed(key).unwrap();
        }
    }
    let pk = pk.into_affine();
    let mut compressed = vec![];
    pk.serialize_compressed(&mut compressed).unwrap();
    assert_eq!(compressed, aggregate);
    let h = Hasher::new(b"BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_")
        .unwrap()
        .hash(msg)
        .unwrap();
    let sig = G2Affine::deserialize_compressed(&cert.sig[..]).unwrap();
    Bls12_381::pairing(pk, h) == Bls12_381::pairing(G1Affine::generator(), sig)
}

#[test]
fn bls_quorum_rejects_low_stake() -> Result<()> {
    let voters = registry();
    let mut low = [false; 644];
    low[643] = true;
    for (selected, valid) in [(fixture_cert().selected, true), (low, false)] {
        let mut w = Witness::new("vote", &[]);
        quorum(&mut w, &selected, &voters)?;
        let t = &w.srel.tables[0];
        let mut hints = vec![0; t.num_hints as usize];
        w.streams[0].fill_batch(0, 1, &mut [0; 21], &mut hints);
        let bits: Vec<_> = hints.iter().map(|&x| x != 0).collect();
        assert_eq!(t.check_forward_satisfies_matrix(&selected, &bits), valid);
    }
    Ok(())
}

fn check_bls_groups(c: &Circuit, selected: &[bool; 644], quorum: u16) {
    let batches = c.batches.borrow();
    let edges = c.edges.borrow();
    for (i, votes) in selected.chunks(8).enumerate() {
        let id = c.table_id(&format!("votor_bls_agg_{i}"));
        let batch = &batches[(id - c.first) as usize];
        let t = &batch.spec;
        assert_eq!(batch.len(), 1);
        assert_eq!(t.onehot_chunks.len(), 1);
        let chunk = t.onehot_chunks[0];
        assert_eq!(chunk.log_width as usize, votes.len());
        assert_eq!(t.constraints.len(), 24 + votes.len());
        assert!(t
            .constraints
            .iter()
            .all(|r| r.is_linear() && r.folded_headroom_ok(1024)));
        assert!(t
            .forward_schedule
            .iter()
            .all(|op| matches!(op, BitSliceOp::Hint { .. })));
        let mut row = checked_arithmetic(batch, 0, &[]);
        let rank = 2 + 768;
        assert_eq!(&row[rank..rank + votes.len()], votes);
        assert!(edges.contains(&WireLink::Copy(
            Port(quorum, 0, 2 + 8 * i as u32),
            Port(id, 0, rank as u32),
            votes.len() as u16,
        )));
        // Change either coordinate, a rank bit or the one-hot selection.
        for bit in [2, 386, rank, chunk.base_wire as usize] {
            row[bit] ^= true;
            assert!(!t.check_assignment(&row));
            row[bit] ^= true;
        }
    }
}

#[test]
fn slot_registry_rom_binds_every_group_and_rank() -> Result<()> {
    let cert = fixture_cert();
    let msg = cert.message();
    let voters = registry();
    let xmd = sha::Xmd::new(&mut vec![], &msg);
    let c = Circuit {
        registry_rom: true,
        ..Circuit::new(&Witness::new("slot", &[]))
    };
    let vote = bls::prove(&c, &cert, &msg, &voters, u16::MAX, &xmd, u16::MAX - 1)?;
    assert!(c.error.get().is_none());
    assert!(field_edges(&c, "votor_", 384));
    let batches = c.batches.borrow();
    assert!(reference(
        &cert,
        &msg,
        &batches[vote.0 as usize].public[139..187]
    ));
    let id = c.table_id("votor_bls_agg");
    let batch = &batches[id as usize];
    let edges = c.edges.borrow();
    let reads: Vec<_> = edges
        .iter()
        .copied()
        .filter(|link| matches!(link, WireLink::Rom(..)))
        .collect();
    assert_eq!(reads.len(), 24);
    assert_eq!(batch.len(), 161);
    let roms = c.roms.borrow();
    assert_eq!(roms.len(), 1);
    assert_eq!(roms[0].reader_table, id);
    for (i, votes) in cert.selected.chunks_exact(4).enumerate() {
        let mut row = checked_arithmetic(batch, i, &[]);
        assert_eq!(&row[770..774], votes);
        assert!(edges.contains(&WireLink::Copy(
            Port(u16::MAX, 0, 2 + 4 * i as u32),
            Port(id, i as u32, 770),
            4,
        )));
        assert!(edges.contains(&WireLink::Pin(Port(id, i as u32, 774), 8, i as u64)));
        assert!(roms_hold(&row, &roms, &reads));
        for bit in [2, 386] {
            row[bit] ^= true;
            assert!(!roms_hold(&row, &roms, &reads));
            row[bit] ^= true;
        }
        for bit in 770..782 {
            row[bit] ^= true;
            assert!(!batch.spec.check_assignment(&row));
            row[bit] ^= true;
        }
    }
    Ok(())
}

#[test]
fn bls_unitary_root_equation() -> Result<()> {
    use ark_bls12_381::{Bls12_381, Fq12, G1Affine, G2Affine};
    use ark_ec::{pairing::Pairing, AffineRepr};
    use ark_ff::{Field as _, Zero};

    let cert = fixture_cert();
    let msg = cert.message();
    let xmd = sha::Xmd::new(&mut vec![], &msg);
    let c = Circuit::new(&Witness::new("vote", &[]));
    let vote = bls::prove(&c, &cert, &msg, &registry(), u16::MAX, &xmd, u16::MAX - 1)?;
    assert!(reference(
        &cert,
        &msg,
        &c.batches.borrow()[vote.0 as usize].public[139..187]
    ));
    assert_eq!(c.error.get(), None);
    assert!(field_edges(&c, "votor_", 384));
    {
        // The last twelve canonical Fp hints are c, in tower order.
        // A low bit flip still encodes a valid field element but must
        // break its links to the unitary and Frobenius computations.
        let mut batches = c.batches.borrow_mut();
        let batch = &mut batches[c.table_id("votor_fp_canonical") as usize];
        let first = batch.len() - 12;
        let word = first * batch.stride();
        batch.rows[word] ^= 1;
        checked_arithmetic(batch, first, &[]);
    }
    assert!(!field_edges(&c, "votor_", 384));

    let single = Bls12_381::miller_loop(G1Affine::generator(), G2Affine::generator());
    assert!(!Bls12_381::final_exponentiation(single).unwrap().is_zero());
    for (value, valid) in [(single.0, false), (Fq12::zero(), false), (Fq12::ONE, true)] {
        let c = Circuit::new(&Witness::new("bls", &[]));
        bls::check_miller(&c, value);
        assert_eq!(c.error.get().is_none(), valid);
        assert_eq!(field_edges(&c, "bls_", 384), valid);
    }
    Ok(())
}

#[test]
fn recomputed_pairing_equation() -> Result<()> {
    // FastFinal for 482658242 from its successor. The high sign bit
    // changes the signature to another valid subgroup point. Switching
    // on an absent signer preserves quorum and changes the aggregate.
    let mut cert = fixture_cert();
    let mut msg = cert.message();
    let voters = registry();
    let mut expected = None;
    assert!(!cert.selected[2]);
    for case in 0..4 {
        match case {
            1 => cert.sig[0] ^= 32,
            2 => {
                cert.sig[0] ^= 32;
                cert.selected[2] = true;
            }
            3 => {
                cert.selected[2] = false;
                msg[9] ^= 1;
            }
            _ => (),
        }
        let c = Circuit::new(&Witness::new("vote", &[]));
        let xmd = sha::Xmd::new(&mut vec![], &msg);
        let vote = bls::prove(&c, &cert, &msg, &voters, u16::MAX, &xmd, u16::MAX - 1)?;
        let native = reference(
            &cert,
            &msg,
            &c.batches.borrow()[vote.0 as usize].public[139..187],
        );
        assert_eq!(native, case == 0);
        assert_eq!(c.error.get().is_none(), native);
        assert_eq!(field_edges(&c, "votor_", 384), native, "fixture {case}");
        if case == 0 {
            check_bls_groups(&c, &cert.selected, u16::MAX);
            // Follow the last compressed byte to the aggregate x residue.
            // Changing that residue must break the fixed arithmetic links.
            let Port(t, r, w) = c
                .edges
                .borrow()
                .iter()
                .find_map(|&edge| match edge {
                    WireLink::Copy(a, b, 8) if a == at(vote, 186 * 8) => Some(b),
                    _ => None,
                })
                .unwrap();
            {
                let mut batches = c.batches.borrow_mut();
                let batch = &mut batches[t as usize];
                let index = r as usize * batch.stride() + (w - 2) as usize / 64;
                batch.rows[index] ^= 1;
            }
            assert!(!field_edges(&c, "votor_", 384));
        }
        let tables: Vec<_> = c
            .batches
            .into_inner()
            .into_iter()
            .map(|b| (b.len(), b.spec))
            .collect();
        let shape = (tables, c.edges.into_inner());
        if let Some(prev) = &expected {
            assert!(*prev == shape, "matrix or wiring depends on case {case}");
        } else {
            expected = Some(shape);
        }
    }
    Ok(())
}

fn fixture_leader() -> Leader {
    Leader {
        signature: hex(concat!(
            "80feadf9944f6dd2ca44371602369aefcaa595d3ef1f29de96f355a1309474aa",
            "df998f81e96f4706ae91a8973871dc0391315d4184e3f27726eb8f071a6b5e07"
        )),
        root: hex("ec8aec333a066659ea9763be718e95b08b5c1badad230cf824397400b8c3291a"),
        sha_rows: [0; 32],
        first_size: 142,
    }
}

#[test]
#[ignore = "standalone folded receipt for a complete FEC signature"]
fn leader_receipt() -> Result<()> {
    let mut w = Witness::new("leader", &[]);
    let c = Circuit::new(&w);
    let anchor = ed::prove(&c, 482658242, &[fixture_leader()])?;
    finish_single(c, &mut w, anchor)?;
    receipt(w, &[0, 256, 512])
}

#[test]
#[ignore = "standalone folded receipt for a complete 426-signer FastFinal certificate"]
fn fast_final_receipt() -> Result<()> {
    let mut w = Witness::new("fast-final", blake3::hash(REGISTRY).as_bytes());
    let cert = fixture_cert();
    let voters = registry();
    quorum(&mut w, &cert.selected, &voters)?;
    let mut sha = vec![];
    let msg = cert.message();
    let xmd = sha::Xmd::new(&mut sha, &msg);
    hashes::compressions(&mut w, Hash::Sha256, sha)?;
    // Use the same registry lookup as the full slot and standalone verifier.
    // The per-group matrices are exercised in recomputed_pairing_equation.
    let c = Circuit {
        registry_rom: true,
        ..Circuit::new(&w)
    };
    bls::prove(&c, &cert, &msg, &voters, 0, &xmd, 1)?;
    finish_single(c, &mut w, 0)?;
    // Bitmap, signed id, G2 signature and G1 aggregate.
    receipt(w, &[2, 644 + 9 * 8, 644 + 43 * 8, 644 + 139 * 8])
}

fn finish_single(c: Circuit, w: &mut Witness, anchor: u16) -> Result<()> {
    w.srel.hotwire = Some(spliff_core::HotwireLinkSpec {
        regions: vec![(anchor, vec![], vec![], vec![])],
        virtual_reads: vec![],
        bindings: vec![],
    });
    c.finish(w)
}

fn receipt(w: Witness, flip: &[usize]) -> Result<()> {
    let engine = spliff_cpu::composite::CompositeEngine::new(4);
    let proof = spliff_prover::try_prove_relation(
        &engine,
        &w.srel,
        &w.statement,
        &w.streams(),
        spliff_core::PrivacyMode::ZkConstantTime,
    )
    .map_err(|e| format!("{} receipt {e:?}", w.srel.name))?;
    let vk = spliff_verify::VerifierKey::from_srel(w.srel);
    assert!(vk.verify(&w.statement, &proof));
    for &pos in flip {
        let mut bad = w.statement.clone();
        bad[pos / 8] ^= 1 << (pos % 8);
        assert!(!vk.verify(&bad, &proof));
    }
    eprintln!("{} receipt, {} bytes", vk.srel.name, proof.len());
    Ok(())
}

fn fixture_cert() -> Cert {
    let mask: [u8; 81] = hex(concat!(
        "fbd3ffdddff3fb7bfffdbffffdfe67fe5e9cfffef6ba4fdf991ecbfe3bfedd9d",
        "bb1b7bf256ff7bfddb7843fc752e4f5cf52d621fa370d02726735d3d0a3f5f0a",
        "9d7a73e693f71b2a34eaa6bffaf89b5c05"
    ));
    Cert {
        agent: 58,
        bits: 643,
        target: 482658242,
        id: hex("6eaf4b2205a902a0552c0b21b2f045a1075fdcbaa69e20238196dbdebbf15927"),
        sig: hex(concat!(
            "a700cb225be55d68b653019d47e9e257e0a5dc35f86697338a4bded73ac9455b",
            "a6d113eb7e4fec600696c8510ded336e03b8f19b96f853b2ef47818fccbf489a",
            "c37520eefc1d28119133a76f741632d923351372359ab7c094d76f41e0575539"
        )),
        selected: std::array::from_fn(|i| mask[i / 8] >> (i % 8) & 1 != 0),
    }
}
