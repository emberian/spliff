use super::*;

// A flip changes a satisfied linear equality iff the column's net
// coefficient is nonzero. Check this for every bit without enumerating
// millions of nearly identical assignments. The trailing random link
// masks are the only non-computational hints.
fn single_bit_coverage(spec: &TableSpec) {
    assert!(spec.constraints.iter().all(SparseRow::is_linear));
    let mut covered = vec![false; spec.num_wires as usize];
    for h in &spec.onehot_chunks {
        covered[h.base_wire as usize..][..1 << h.log_width].fill(true);
    }
    let mut col = vec![0i64; covered.len()];
    for eq in &spec.constraints {
        for (w, k) in eq.coefficients() {
            col[w as usize] += k;
        }
        for (w, _) in eq.coefficients() {
            let i = w as usize;
            covered[i] |= col[i] != 0;
            col[i] = 0;
        }
    }
    for (i, &ok) in covered[..covered.len() - 16 * BLIND_BYTES]
        .iter()
        .enumerate()
        .skip(2)
    {
        assert!(ok, "{} wire {i}", spec.name);
    }
}

fn row(w: &Witness, t: usize, i: u64) -> (Vec<bool>, Vec<bool>) {
    let spec = &w.srel.tables[t];
    let mut p = vec![0; spec.public_ties.div_ceil(32) as usize];
    let mut h = vec![0; spec.num_hints as usize];
    w.streams()[t].fill_batch(i, 1, &mut p, &mut h);
    (
        (0..spec.public_ties as usize)
            .map(|j| p[j / 32] >> (j % 32) & 1 != 0)
            .collect(),
        h.into_iter().map(|x| x != 0).collect(),
    )
}

#[test]
fn integer_rows() -> Result<()> {
    for n in [16, 64] {
        let a = build(MODEL_BYTES, &EXAMPLE[..n], false, None)?;
        let w = &a.witness;
        if n == 16 {
            reference(&a, &EXAMPLE[..n], None);
        }
        assert!(w.srel.encode().len() <= 64 << 20);
        assert_eq!(
            w.srel
                .shout_roms
                .iter()
                .filter(|r| r.addr_chunks.len() == 2 && r.log_entries == 16)
                .count(),
            2 * HEAD
        );
        assert_eq!(
            w.srel
                .shout_roms
                .iter()
                .filter(|r| r.name.starts_with("expert_w4"))
                .count(),
            2
        );
        for (t, spec) in w.srel.tables.iter().enumerate() {
            assert!(spliff_core::b4::layout(spec.num_wires as usize).is_some());
            single_bit_coverage(spec);
            for i in [
                0,
                w.streams()[t].total_rows() / 2,
                w.streams()[t].total_rows() - 1,
            ] {
                let (p, h) = row(w, t, i);
                assert!(
                    spec.check_forward_satisfies_matrix(&p, &h),
                    "{} row {i}",
                    spec.name
                );
            }
        }
    }
    Ok(())
}

// Independent scalar inference uses an ordinary chronological KV cache,
// dense coefficient indexing and native division. Compare intermediate
// probabilities and routes as well as every token's prediction.
fn reference(a: &Artifact, prompt: &[u8], adapter: Option<&[i8]>) {
    let w = &a.witness;
    let at = |i: usize| i64::from(MODEL_BYTES[i] as i8);
    let clip = |n: i64| n.clamp(-128, 127);
    let scale = |n: i64| clip((n + 8) >> 4);
    let rms = |x: &[i64]| {
        let m = x.iter().map(|&v| v * v).sum::<i64>() / 64;
        let inv = (262144 / (5 + m)).isqrt();
        x.iter()
            .map(|v| clip((v * inv + 16) >> 5))
            .collect::<Vec<_>>()
    };
    let lin = |start: usize, x: &[i64], i: usize| {
        (0..D).map(|j| at(start + D * i + j) * x[j]).sum::<i64>()
    };
    let project = |start, x: &[i64]| (0..D).map(|i| scale(lin(start, x, i))).collect::<Vec<_>>();
    let soft = |s: &[i64]| {
        let m = *s.iter().max().unwrap();
        let exps: Vec<_> = s
            .iter()
            .map(|v| i64::from(tables::EXP_TABLE[(v - m + 255) as usize]))
            .collect();
        let sum: i64 = exps.iter().sum();
        exps.iter().map(|e| e * 255 / sum).collect::<Vec<_>>()
    };
    let read = |t: usize, i: usize| {
        let (p, h) = row(w, t, i as u64);
        w.srel.tables[t].checked_row(&p, &h).unwrap()
    };
    let mut keys = vec![];
    let mut values = vec![];
    for (t, &id) in prompt.iter().enumerate() {
        let x: Vec<_> = (0..D)
            .map(|d| at(id as usize * D + d) + at(POS + t * D + d))
            .collect();
        let n = rms(&x);
        let mut q = project(Q, &n);
        if let Some(ab) = adapter {
            let h = scale((0..D).map(|d| n[d] * i64::from(ab[d])).sum());
            for d in 0..D {
                q[d] = scale(lin(Q, &n, d) + h * i64::from(ab[D + d]));
            }
        }
        keys.push(project(K, &n));
        values.push(project(V, &n));
        let mut heads = [0; D];
        for h in 0..HEADS {
            let range = h * HEAD..(h + 1) * HEAD;
            let scores: Vec<_> = keys
                .iter()
                .map(|k| {
                    let dot = range.clone().map(|d| q[d] * k[d]).sum::<i64>();
                    ((dot + 32) >> 6).clamp(-64, 63)
                })
                .collect();
            let p = soft(&scores);
            let bits = read(1, HEADS * t + h);
            let base = a.marks[1]["probability"] as usize;
            for lag in 0..prompt.len() {
                let value = (0..8)
                    .map(|b| i64::from(bits[base + 8 * lag + b]) << b)
                    .sum::<i64>();
                assert_eq!(value, if lag <= t { p[t - lag] } else { 0 });
            }
            for d in range {
                heads[d] = (127 + p.iter().zip(&values).map(|(p, v)| p * v[d]).sum::<i64>())
                    .div_euclid(255);
            }
        }
        let y: Vec<_> = project(O, &heads)
            .iter()
            .zip(x)
            .map(|(v, x)| clip(v + x))
            .collect();
        let n = rms(&y);
        let logits: Vec<_> = (0..E).map(|i| scale(lin(ROUTER, &n, i))).collect();
        let mut order: Vec<_> = (0..E).collect();
        order.sort_by_key(|&i| -logits[i]);
        let bits = read(3, t);
        assert!(bits[a.marks[3]["first"] as usize + order[0]]);
        assert!(bits[a.marks[3]["second"] as usize + order[1]]);
        let p = soft(
            &order[..2]
                .iter()
                .map(|&i| logits[i].clamp(-64, 63))
                .collect::<Vec<_>>(),
        );
        let mut sum = [127; D];
        for i in 0..2 {
            let start = EXPERT + 3 * D * D * order[i];
            let g = project(start, &n);
            let u = project(start + D * D, &n);
            let z: Vec<_> = (0..D)
                .map(|j| scale(u[j] * i64::from(tables::SILU_TABLE[(128 + g[j]) as usize])))
                .collect();
            for (total, v) in sum.iter_mut().zip(project(start + 2 * D * D, &z)) {
                *total += p[i] * v;
            }
        }
        let final_x: Vec<_> = (0..D)
            .map(|d| clip(y[d] + sum[d].div_euclid(255)))
            .collect();
        let next = (0..256)
            .max_by_key(|&i| (lin(LM, &final_x, i), std::cmp::Reverse(i)))
            .unwrap();
        assert!(bits[a.marks[3]["prediction"] as usize + next]);
        let stride = w.srel.tables[0].public_ties as usize / 8;
        assert_eq!(
            w.statement[stride * prompt.len() + 4 * t + 1] as usize,
            if t + 1 == prompt.len() { next } else { 0 }
        );
    }
}

#[test]
fn check_reference_and_private_adapter() -> Result<()> {
    assert!(committed_transformer(15).is_err());
    assert!(committed_transformer(65).is_err());
    assert!(private_prompt(EXAMPLE, Some(&[0; 127])).is_err());
    assert!(private_prompt(EXAMPLE, Some(&[8; 128])).is_err());
    let adapter: [i8; 128] = std::array::from_fn(|j| (j % 16) as i8 - 8);
    let prompt: Vec<_> = (0..17).map(|i| (i * 79) as u8).collect();
    let a = build(MODEL_BYTES, &prompt, true, Some(&adapter))?;
    reference(&a, &prompt, Some(&adapter));
    for spec in &a.witness.srel.tables {
        single_bit_coverage(spec);
    }
    let mut ab = adapter;
    ab[0] += 1;
    let b = private_prompt(&[255; 17], Some(&ab))?;
    assert_eq!(a.witness.srel.vk_digest(), b.srel.vk_digest());
    assert_ne!(a.witness.statement, b.statement);
    let (mut public, mut hints) = row(&a.witness, 0, 0);
    let spec = &a.witness.srel.tables[0];
    assert!(spec.check_forward_satisfies_matrix(&public, &hints));
    for offset in [4, 4 + IMAGE] {
        public[8 * offset] ^= true;
        assert!(!spec.check_forward_satisfies_matrix(&public, &hints));
        public[8 * offset] ^= true;
    }
    let i = (a.marks[0]["adapter"] - spec.public_ties - 2) as usize;
    hints[i] ^= true;
    assert!(!spec.check_forward_satisfies_matrix(&public, &hints));
    Ok(())
}

struct Changed<'a> {
    source: &'a dyn TableInputStream,
    changes: Vec<usize>,
}
impl TableInputStream for Changed<'_> {
    fn total_rows(&self) -> u64 {
        self.source.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        self.source.fill_batch(start, n, p, h);
        if start == 0 && n > 0 {
            for &i in &self.changes {
                h[i * n.div_ceil(32)] ^= 1;
            }
        }
    }
}

fn prove(
    w: &Witness,
    streams: &[&dyn TableInputStream],
) -> std::result::Result<Vec<u8>, spliff_prover::ProveError> {
    spliff_prover::try_prove_relation_with_profile(
        &spliff_cpu::CpuEngine::new(),
        &w.srel,
        &w.statement,
        streams,
        PrivacyMode::ZkConstantTime,
        spliff_core::TerminalProfile::CompactZk,
    )
}

#[test]
fn standalone_and_forged_inputs() -> Result<()> {
    use spliff_verify::VerifierKey;
    let a = build(MODEL_BYTES, &EXAMPLE[..16], false, None)?;
    let w = &a.witness;
    let bytes = w.srel.encode();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&bytes).unwrap());
    assert_eq!(&vk.vk_digest, blake3::hash(&bytes).as_bytes());
    let mut proof = prove(w, &w.streams()).unwrap();
    assert!(!spliff_core::SpliffProof::from_bytes(&proof)
        .unwrap()
        .needs_replay());
    assert!(vk.verify(&w.statement, &proof));
    let mut statement = w.statement.clone();
    for i in [1, 4, 16 * 36 + 15 * 4 + 1] {
        statement[i] ^= 1;
        assert!(!vk.verify(&statement, &proof));
        statement[i] ^= 1;
    }
    let (p, h) = row(w, 0, 0);
    for pos in [
        0,
        POS,
        Q,
        K,
        V,
        O,
        ROUTER,
        EXPERT,
        LM - 1,
        LM,
        MODEL_BYTES.len() - 1,
    ] {
        let mut model = MODEL_BYTES.to_vec();
        model[pos] ^= 1;
        let b = build(&model, &EXAMPLE[..16], false, None)?;
        assert!(!b.witness.srel.tables[0].check_forward_satisfies_matrix(&p, &h));
        let other = VerifierKey::from_srel(b.witness.srel);
        assert_ne!(other.vk_digest, vk.vk_digest);
        assert!(!other.verify(&w.statement, &proof));
    }
    // Flip all eight bits of representative activation words independently.
    // For each class also submit a malformed stream to the real prover.
    for (t, mark) in [
        (0, "query"),
        (1, "lag_one"),
        (1, "probability"),
        (1, "denominator"),
        (1, "remainder"),
        (3, "activation"),
        (3, "second"),
    ] {
        let spec = &w.srel.tables[t];
        let (p, mut h) = row(w, t, 0);
        let index = |name: &str| (a.marks[t][name] - spec.public_ties - 2) as usize;
        let b = index(mark);
        let changes = if mark == "second" {
            let one = |base: usize| (0..E).find(|i| h[base + i]).unwrap();
            let first = one(index("first"));
            let second = one(b);
            let other = (0..E).find(|&i| i != first && i != second).unwrap();
            vec![b + second, b + other]
        } else {
            for bit in 0..8 {
                h[b + bit] ^= true;
                assert!(
                    !spec.check_forward_satisfies_matrix(&p, &h),
                    "{mark} bit {bit}"
                );
                h[b + bit] ^= true;
            }
            vec![b]
        };
        for &i in &changes {
            h[i] ^= true;
        }
        assert!(!spec.check_forward_satisfies_matrix(&p, &h), "{mark}");
        let mut streams = w.streams();
        let bad = Changed {
            source: streams[t],
            changes,
        };
        streams[t] = &bad;
        match prove(w, &streams) {
            Ok(bytes) => assert!(!vk.verify(&w.statement, &bytes), "{mark}"),
            Err(spliff_prover::ProveError::Sumcheck | spliff_prover::ProveError::InvalidRow) => (),
            Err(e) => panic!("unexpected failure on {mark}: {e:?}"),
        }
    }
    let mid = proof.len() / 2;
    proof[mid] ^= 1;
    assert!(!vk.verify(&w.statement, &proof));
    Ok(())
}

// Exercise all 65,536 byte pairs on the same matrix. The values supplied
// by the table must also equal ordinary signed multiplication.
#[test]
fn exhaustive_byte_rom_and_tie_order() {
    let mut r = Region::default();
    for x in -128..=127 {
        let mut c = Circuit::new("product", x == -128, 0);
        let u = c.signed(x, 8);
        let v: Vec<_> = (-128..=127).map(|y| c.signed(y, 8)).collect();
        let reads = ProductRom::signed().attention(&mut c, u, &v, |_| false);
        for (y, z) in (-128..=127).zip(reads) {
            assert_eq!(z.n, x * y);
            let expected = c.signed(x * y, 16);
            c.eq(|p| {
                z.add(p, 1);
                expected.add(p, -1);
            });
        }
        let logits: Vec<_> = (0..E).map(|_| c.signed(x, 8)).collect();
        let (first, _) = layers::argmax(&mut c, &logits, None);
        let (second, _) = layers::argmax(&mut c, &logits, Some(first));
        assert_eq!((first.index, second.index), (0, 1));
        r.push(c);
    }
    let spec = r.spec.unwrap();
    for row in r.rows {
        let hints: Vec<_> = (0..spec.num_hints as usize)
            .map(|i| row[i / 64] >> (i % 64) & 1 != 0)
            .collect();
        assert!(spec.check_forward_satisfies_matrix(&[], &hints));
    }
}

#[test]
fn private_receipt_binds_images() -> Result<()> {
    let adapter: [i8; 128] = std::array::from_fn(|i| 7 - (i % 16) as i8);
    let w = private_prompt(&EXAMPLE[..17], Some(&adapter))?;
    let vk = spliff_verify::VerifierKey::from_srel(w.srel.clone());
    let proof = prove(&w, &w.streams()).unwrap();
    assert!(vk.verify(&w.statement, &proof));
    for byte in [4, 4 + IMAGE] {
        let mut changed = w.statement.clone();
        changed[byte] ^= 1;
        assert!(!vk.verify(&changed, &proof));
    }
    Ok(())
}
