use super::*;
use crate::tests::{check_row, check_stage1};
use spliff_verify::{folded::FoldedLayout, links::fold::Layout};

type Rows = Vec<Vec<Vec<bool>>>;

fn wires(rows: &Rows, Port(t, r, w): Port, n: usize) -> &[bool] {
    &rows[t as usize][r as usize][w as usize..w as usize + n]
}
fn holds(rows: &Rows, link: WireLink) -> bool {
    match link {
        Copy(a, b, n) => wires(rows, a, n as usize) == wires(rows, b, n as usize),
        Pin(p, n, v) => wires(rows, p, n as usize)
            .iter()
            .enumerate()
            .all(|(i, &b)| b == (v >> i & 1 != 0)),
        WireLink::CopyStride(..) | WireLink::PinStride(..) => {
            (0..link.repetitions()).all(|i| holds(rows, link.instance(i).unwrap()))
        }
        WireLink::Xor { .. } => xor_holds(link, rows),
        WireLink::Product {
            table,
            a,
            b,
            out,
            a_bits,
            b_bits,
        } => rows[table as usize].iter().all(|row| {
            field(row, a, a_bits.into()) * field(row, b, b_bits.into())
                == field(row, out, (a_bits + b_bits).into())
        }),
        _ => panic!("unexpected virtual link"),
    }
}
fn layout(w: &Witness) {
    let counts = w
        .streams()
        .iter()
        .map(|s| s.total_rows() as usize)
        .collect();
    let l = Layout::new(&w.srel, counts, &w.statement).unwrap();
    assert!(FoldedLayout::new(&w.srel, &l).unwrap().non_linear);
}
fn assignments(w: &Witness) -> Rows {
    layout(w);
    let rows: Rows = w
        .streams()
        .iter()
        .enumerate()
        .map(|(id, s)| {
            assert!(w.srel.tables[id].check_schedule());
            (0..s.total_rows()).map(|i| check_row(w, id, i)).collect()
        })
        .collect();
    for &link in &w.srel.hotwire.as_ref().unwrap().bindings {
        assert!(holds(&rows, link), "{link:?}");
    }
    rows
}
#[test]
fn shake_absorb_ml_dsa_blocks() -> Result<()> {
    let w = batch(None, 1)?;
    let rows = assignments(&w);
    let id = w.srel.tables.iter().position(|t| t.name == "shake256_absorb").unwrap();
    assert_eq!(rows[id].len(), 7);
    check_stage1(&w, id);
    let first = rows[KECCAK as usize].len() - 7;
    for (i, row) in rows[id].iter().enumerate() {
        let state = &rows[KECCAK as usize][first + i];
        assert_eq!(&row[XOR as usize..], &state[INPUT as usize..][..RATE as usize]);
    }
    Ok(())
}

#[test]
fn signature_record() -> Result<()> {
    let w = batch(None, 1)?;
    assert_eq!(w.streams()[0].total_rows(), 8);
    let (key, statement) = ml_dsa44_preprocess(&w.statement[..PUBLIC])?;
    assert_eq!(statement, w.statement);
    assert!(key == w.srel);
    let rows = assignments(&w);
    let decoded = SrelBundle::decode(&w.srel.encode()).unwrap();
    assert!(decoded == w.srel);
    for (i, t) in decoded.tables.iter().enumerate() {
        eprintln!(
            "{}: {} rows, {} wires, {} constraints",
            t.name,
            rows[i].len(),
            t.num_wires,
            t.constraints.len()
        );
        check_stage1(&w, i);
    }
    Ok(())
}

fn field(bits: &[bool], base: u32, n: usize) -> i64 {
    bits[base as usize..][..n]
        .iter()
        .enumerate()
        .map(|(j, &b)| (b as i64) << j)
        .sum()
}
pub(super) fn rebuild(t: &TableSpec, write: impl FnOnce(&mut Row)) -> Vec<bool> {
    let n = t.num_hints as usize;
    let mut data = vec![0; n.div_ceil(64)];
    let mut row = Row {
        data: &mut data,
        pos: 0,
    };
    write(&mut row);
    assert_eq!(row.pos, n);
    let bits: Vec<_> = (0..n).map(|j| data[j / 64] >> (j % 64) & 1 != 0).collect();
    t.checked_row(&[], &bits)
        .expect("locally valid replacement")
}

#[test]
fn coordinated_edits_fail_the_serialized_relation() -> Result<()> {
    let w = batch(None, 1)?;
    let mut rows = assignments(&w);
    let s = SrelBundle::decode(&w.srel.encode()).unwrap();
    let links = &s.hotwire.as_ref().unwrap().bindings;
    let failures = |rows: &Rows| {
        links
            .iter()
            .copied()
            .filter(|&e| !holds(rows, e))
            .collect::<Vec<_>>()
    };
    let id = |name: &str| s.tables.iter().position(|t| t.name == name).unwrap();
    let (az, ntt, prod, abs, ch) = (
        id("az_minus_ct1"),
        id("ntt256"),
        id("ntt_product"),
        id("shake256_absorb"),
        id("challenge"),
    );
    let insert = |row: &mut [bool], base: u32, n: usize, x: i64| {
        for j in 0..n {
            row[base as usize + j] = x >> j & 1 != 0;
        }
    };

    // Mutations here rebuild the whole coefficient block, including
    // every auxiliary distance and carry, before testing the links.
    let replace = |src: &[bool], new_z: Option<i64>, clear: Option<usize>| {
        let mut z: [i64; coeff::LANES as usize] =
            from_fn(|i| field(src, coeff::Z + 23 * i as u32, 23));
        let w: [i64; coeff::LANES as usize] = from_fn(|i| field(src, coeff::W + 23 * i as u32, 23));
        let mut h: [bool; coeff::LANES as usize] = from_fn(|i| src[coeff::HINT as usize + i]);
        if let Some(x) = new_z {
            z[0] = x;
        }
        if let Some(i) = clear {
            h[i] = false;
        }
        rebuild(&s.tables[az], |row| coeff::write(row, &z, &w, &h))
    };
    let orig = rows[az][0].clone();
    let z = i64::from(field(&orig, coeff::Z, 23) == 0);
    rows[az][0] = replace(&orig, Some(z), None);
    assert_eq!(
        failures(&rows),
        [Copy(
            Port(az as u16, 0, coeff::Z),
            Port(ntt as u16, 0, 2),
            23 * coeff::LANES as u16
        )]
    );
    // Recompute the transform and every quotient. Even with a fresh
    // pointwise quotient the old w cannot match modulo Q.
    let orig_ntt = rows[ntt][0].clone();
    let mut poly = from_fn(|i| field(&orig_ntt, 2 + 23 * i as u32, 23));
    poly[0] = z;
    rows[ntt][0] = rebuild(&s.tables[ntt], |row| ntt::write_transform(row, &poly));
    let [Copy(src, Port(dst, 0, base), width)]: [WireLink; 1] = failures(&rows).try_into().unwrap()
    else {
        panic!("expected NTT edge")
    };
    assert_eq!(dst as usize, prod);
    let mut altered = rows[prod][0].clone();
    altered[base as usize..][..width as usize].copy_from_slice(wires(&rows, src, width as usize));
    assert!(!s.tables[prod].check_assignment(&altered));
    assert!(s.tables[prod].constraints.iter().any(|eq| {
        let residual: i64 = eq
            .coefficients()
            .map(|(wire, k)| k * altered[wire as usize] as i64)
            .sum();
        residual.rem_euclid(Q) != 0
    }));
    rows[ntt][0] = orig_ntt;
    rows[az][0] = orig;

    // Recompute the Popcount schedule when replacing the bitmap.
    let rebuild_challenge = |src: &[bool]| {
        s.tables[ch].checked_row(
            &src[2..SEED as usize],
            &src[SEED as usize..][..s.tables[ch].num_hints as usize],
        )
    };
    let index = (0..1024)
        .find(|&i| rows[ch][0][HINTS as usize + i])
        .unwrap();
    let j = index / coeff::LANES as usize;
    let saved = rows[az][j].clone();
    let saved_ch = rows[ch][0].clone();
    rows[az][j] = replace(&saved, None, Some(index % coeff::LANES as usize));
    rows[ch][0][HINTS as usize + index] = false;
    insert(&mut rows[ch][0], SLACK, 7, field(&saved_ch, SLACK, 7) + 1);
    rows[ch][0] = rebuild_challenge(&rows[ch][0]).unwrap();
    let bad = failures(&rows);
    assert!(!bad.is_empty() && bad.iter().all(|edge| matches!(edge, Copy(Port(a,k,b),Port(d,_,_),_) if *a as usize==az && *k as usize==j && *b>=coeff::W1 && *d as usize==abs)));
    rows[az][j] = saved;
    rows[ch][0] = saved_ch;

    // A valid new permutation with the wrong incoming capacity. Its
    // entire local matrix holds, but the previous state no longer links.
    let saved = rows[0][2].clone();
    let mut input = saved[INPUT as usize..][..1600].to_vec();
    input[RATE as usize] ^= true;
    rows[0][2] = s.tables[0].checked_row(&[], &input).unwrap();
    assert!(failures(&rows).contains(&Copy(Port(0, 1, OUT + RATE), Port(0, 2, INPUT + RATE), 512)));
    rows[0][2] = saved;

    // Change both rate operands, preserving their XOR. The incoming
    // rate and payload must both disagree with their source links.
    let saved = rows[abs][1].clone();
    let mut h = saved[2..BLOCK as usize + RATE as usize].to_vec();
    h[0] ^= true;
    h[RATE as usize] ^= true;
    rows[abs][1] = s.tables[abs].checked_row(&[], &h).unwrap();
    assert_eq!(failures(&rows).len(), 2);
    assert!(failures(&rows).contains(&Copy(Port(0, 1, OUT), Port(abs as u16, 1, 2), RATE as u16)));
    rows[abs][1] = saved;

    // A bitmap of weight 81 cannot be represented by the slack.
    let mut heavy = rows[ch][0].clone();
    heavy[HINTS as usize..SLACK as usize].fill(false);
    heavy[HINTS as usize..][..81].fill(true);
    insert(&mut heavy, SLACK, 7, 0);
    assert!(rebuild_challenge(&heavy).is_none());
    for name in ["sample_rejection", "sample_in_ball", "ntt256"] {
        let i = id(name);
        let t = &s.tables[i];
        for bit in [2, t.num_wires / 2, t.num_wires - 1] {
            rows[i][0][bit as usize] ^= true;
            assert!(!t.check_assignment(&rows[i][0]), "{name} wire {bit}");
            rows[i][0][bit as usize] ^= true;
        }
    }
    // Keep the local challenge equality true. Both external endpoints
    // must independently reject the replacement.
    for b in [SEED, DIGEST] {
        rows[ch][0][b as usize] ^= true;
    }
    assert!(s.tables[ch].check_assignment(&rows[ch][0]));
    assert_eq!(
        failures(&rows),
        [
            Copy(Port(ch as u16, 0, SEED), Port(0, 0, INPUT), 256),
            Copy(Port(0, 7, OUT), Port(ch as u16, 0, DIGEST), 256),
        ]
    );
    Ok(())
}

#[test]
fn canonical_residues_and_extreme_coefficients() {
    let t = coeff::spec();
    // (w, HighBits(w), UseHint(1,w)). Cover the closed positive tie,
    // zero-low decrement, and the exceptional interval adjacent to Q.
    let cases = [
        (0, 0, 43),
        (1, 0, 1),
        (95232, 0, 1),
        (95233, 1, 0),
        (190464, 1, 0),
        (190465, 1, 2),
        (Q - 95233, 43, 0),
        (Q - 95232, 0, 43),
        (Q - 1, 0, 43),
    ];
    let z: [i64; coeff::LANES as usize] = from_fn(|i| [-MAX_Z, 0, MAX_Z][i % 3].rem_euclid(Q));
    let w: [i64; coeff::LANES as usize] = from_fn(|i| cases[i / 6 % cases.len()].0);
    let hints: [bool; coeff::LANES as usize] = from_fn(|i| i % 6 >= 3);
    let mut row = rebuild(&t, |r| coeff::write(r, &z, &w, &hints));
    for (i, &hint) in hints.iter().enumerate() {
        let (_, hi, adjusted) = cases[i / 6 % cases.len()];
        assert_eq!(
            field(&row, coeff::W1 + 6 * i as u32, 6),
            if hint { adjusted } else { hi }
        );
    }
    for j in 2..row.len() {
        row[j] ^= true;
        assert!(!t.check_assignment(&row), "wire {j}");
        row[j] ^= true;
    }
}

#[test]
fn mixed_keys_and_non_power_of_two_batches() -> Result<()> {
    let mut data = vec![];
    for i in 1..=3 {
        let sk = SigningKey::<MlDsa44>::from_seed(&[i; 32].into());
        let msg = [i + 1; 32];
        data.extend_from_slice(&sk.verifying_key().encode());
        data.extend_from_slice(&msg);
        data.extend_from_slice(&sk.sign(&msg).encode());
    }
    let w = linked(&data)?;
    let (key, statement) = ml_dsa44_relation(&w.statement[..3 * PUBLIC], &[1; 3])?;
    assert_eq!(statement, w.statement);
    assert!(key == w.srel);
    let mut rows = assignments(&w);
    let product = w
        .srel
        .tables
        .iter()
        .position(|t| t.name == "ntt_product_mixed")
        .unwrap();
    check_stage1(&w, product);
    let t = &w.srel.tables[product];
    assert_eq!((t.num_wires, t.constraints.len()), (13210, 32));
    let mut products = 0;
    for &link in &w.srel.hotwire.as_ref().unwrap().bindings {
        if let WireLink::Product {
            table,
            out,
            a_bits,
            b_bits,
            ..
        } = link
        {
            assert_eq!((table as usize, a_bits, b_bits), (product, 23, 23));
            for bit in [out, out + 22, out + 23, out + 45] {
                rows[product][ntt::RUNS][bit as usize] ^= true;
                assert!(!holds(&rows, link));
                assert!(!t.check_assignment(&rows[product][ntt::RUNS]));
                rows[product][ntt::RUNS][bit as usize] ^= true;
            }
            products += 1;
        }
    }
    assert_eq!(products, 5 * t.constraints.len());
    rows[product][ntt::RUNS][2] ^= true;
    assert!(w
        .srel
        .hotwire
        .as_ref()
        .unwrap()
        .bindings
        .iter()
        .any(|&e| !holds(&rows, e)));
    Ok(())
}

#[test]
#[ignore = "full deterministic ML-DSA-44 batch"]
fn full_batch() -> Result<()> {
    let w = batch(None, 1024)?;
    layout(&w);
    for (id, rows) in [8192, 16384, 1024, 7168, 9216, 1024, 1024, 1024]
        .into_iter()
        .enumerate()
    {
        assert_eq!(w.streams[id].total_rows(), rows);
        for i in [0, 31, 32, rows / 2, rows - 1] {
            check_row(&w, id, i);
        }
        check_stage1(&w, id);
    }
    Ok(())
}

#[test]
fn verifier_shape_and_extra_squeeze() -> Result<()> {
    let public = [0; PUBLIC];
    assert!(ml_dsa44_relation(&public, &[0]).is_err());
    assert!(ml_dsa44_relation(&public[..PUBLIC - 1], &[1]).is_err());
    let (s, statement) = ml_dsa44_relation(&public, &[2])?;
    let counts = vec![9, 16, 1, 7, 9, 1, 2, 1];
    Layout::new(&s, counts, &statement).unwrap();
    let links = &s.hotwire.as_ref().unwrap().bindings;
    assert!(links.contains(&Copy(Port(0, 0, OUT), Port(0, 1, INPUT), 1600)));
    assert!(links.contains(&Copy(Port(0, 8, OUT), Port(2, 0, DIGEST), 256)));
    let trial = s
        .tables
        .iter()
        .position(|t| t.name == "sample_rejection")
        .unwrap() as u16;
    assert!(links
        .iter()
        .any(|e| matches!(e,Copy(Port(0,1,OUT),Port(t,1,_),1088) if *t==trial)));
    Ok(())
}

// One signature through the real prover and verifier. The verifier's key
// and statement are rebuilt from the public key and the message alone.
//
// Public ties: a receipt whose claim names another message bit than the
// public row holds is rejected.
//
// Challenge links: a challenge row that holds another c_tilde in both of
// its copies is locally valid. The two links that bind those copies (the
// seed absorbed for SampleInBall and the recomputed digest) must refuse
// it: either the honest prover does, or its receipt does not verify.
#[test]
fn one_signature_receipts() -> Result<()> {
    use spliff_prover::{folded::prove_folded_standalone, ProveError};
    let w = batch(None, 1)?;
    let (key, statement) = ml_dsa44_preprocess(&w.statement[..PUBLIC])?;
    assert!(key == w.srel);
    assert_eq!(statement, w.statement);
    let streams = w.streams();
    crate::reprove::assert_public_ties_bind(&key, &statement, &streams, &[8 * 1312]);

    struct Changed<'a>(&'a dyn TableInputStream);
    impl TableInputStream for Changed<'_> {
        fn total_rows(&self) -> u64 {
            1
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            self.0.fill_batch(start, n, p, h);
            if n > 0 {
                h[0] ^= 1;
                h[256] ^= 1;
            }
        }
    }
    let ch = key
        .tables
        .iter()
        .position(|t| t.name == "challenge")
        .unwrap();
    let t = &key.tables[ch];
    assert_eq!(streams[ch].total_rows(), 1);
    let changed = Changed(streams[ch]);
    let mut public = vec![0; t.public_ties.div_ceil(32) as usize];
    let mut hints = vec![0; t.num_hints as usize];
    changed.fill_batch(0, 1, &mut public, &mut hints);
    let public: Vec<_> = (0..t.public_ties as usize)
        .map(|i| public[i / 32] >> (i % 32) & 1 != 0)
        .collect();
    let hints: Vec<_> = hints.iter().map(|&x| x != 0).collect();
    assert!(t.checked_row(&public, &hints).is_some());
    let mut forged = streams.clone();
    forged[ch] = &changed;
    let vk = spliff_verify::VerifierKey::from_srel(key);
    let profile = spliff_core::TerminalProfile::CompactZk;
    match prove_folded_standalone(&vk, &statement, &forged, profile) {
        Ok(invalid) => assert!(!vk.verify(&statement, &invalid)),
        Err(ProveError::InvalidRow | ProveError::Sumcheck) => {}
        Err(e) => panic!("unrelated prover failure: {e:?}"),
    }
    Ok(())
}

#[test]
fn strided_public_batch_size() -> Result<()> {
    let n = 1024;
    let public = vec![0; n * PUBLIC];
    let (s, stmt) = ml_dsa44_relation(&public, &vec![1; n])?;
    let links = &s.hotwire.as_ref().unwrap().bindings;
    let count: usize = links.iter().map(|l| usize::from(l.repetitions())).sum();
    let bytes = s.encode();
    let payload = |l: &WireLink| match l {
        Copy(..) => 23,
        Pin(..) => 20,
        WireLink::CopyStride(..) => 33,
        WireLink::PinStride(..) => 26,
        WireLink::Xor { .. } => 17,
        _ => unreachable!(),
    };
    let expanded: usize = links
        .iter()
        .map(|l| payload(&l.instance(0).unwrap()) * usize::from(l.repetitions()))
        .sum();
    let compact: usize = links.iter().map(payload).sum();
    eprintln!(
        "ML-DSA-44 {n} bindings {count} -> {}, bytes {expanded} -> {compact}, relation {} -> {}",
        links.len(),
        bytes.len() + expanded - compact,
        bytes.len()
    );
    assert!(compact * 16 < expanded);
    assert!(SrelBundle::decode(&bytes) == Some(s.clone()));
    Layout::new(
        &s,
        vec![8192, 16384, 1024, 7168, 9216, 1024, 1024, 1024],
        &stmt,
    )
    .unwrap();
    Ok(())
}
