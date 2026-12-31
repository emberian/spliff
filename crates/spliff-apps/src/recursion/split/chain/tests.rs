use super::*;
use crate::reprove;
use spliff_cpu::CpuEngine;
use spliff_prover::{ProveError, TableInputStream};
use std::time::Instant;

const PROFILE: TerminalProfile = TerminalProfile::CompactZk;

fn lock() -> std::sync::MutexGuard<'static, ()> {
    super::super::super::tests::lock()
}

// A head that no chain reaches, so that no public field is zero.
const HEAD: Head = Head {
    depth: 7,
    program: Some([0x44; 32]),
    step: [0x11; 32],
    matrix: [0x22; 32],
    state: [0x33; 32],
};

fn active_wires(key: &VerifierKey, proof: &[u8]) -> u64 {
    let p = SpliffProof::from_bytes(proof).unwrap();
    assert_eq!(p.vk_digest, key.vk_digest);
    key.srel
        .tables
        .iter()
        .zip(&p.tables)
        .map(|(t, row)| u64::from(t.num_wires) * row.active_rows)
        .sum()
}

struct Run {
    tags: Vec<u8>,
    // heads[i] is the head before extension i. The last one is the tip.
    heads: Vec<Head>,
    extensions: Vec<Extension>,
    wires: Vec<[u64; 2]>,
}

// Extend the genesis head once per child, verifying each extension as it
// arrives, and print one line of measurements per position.
fn run(key: &ChainKey, children: &[Child]) -> Result<Run> {
    let cpu = CpuEngine::new();
    let mut chain = Chain::new(PROFILE)?;
    let mut out = Run {
        tags: vec![],
        heads: vec![*chain.head()],
        extensions: vec![],
        wires: vec![],
    };
    for (i, child) in children.iter().enumerate() {
        let before = *chain.head();
        let t = Instant::now();
        let e = chain.advance(&cpu, child)?;
        let prove_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let next = key.verify_extension(&before, child.statement[0], &e);
        let verify_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(next, Some(*chain.head()), "extension {}", i + 1);
        assert_eq!(
            e.state,
            wire::combine(before.state, *blake3::hash(&child.statement).as_bytes())
        );
        let wires = [
            active_wires(&key.step, &e.step_proof),
            active_wires(&key.matrix, &e.matrix_proof),
        ];
        eprintln!(
            "EXTENSION position={} threads={} step_wires={} matrix_wires={} prove_ms={prove_ms:.1} \
             step_bytes={} matrix_bytes={} verify_ms={verify_ms:.1}",
            i + 1,
            rayon::current_num_threads(),
            wires[0],
            wires[1],
            e.step_proof.len(),
            e.matrix_proof.len(),
        );
        out.tags.push(child.statement[0]);
        out.heads.push(*chain.head());
        out.extensions.push(e);
        out.wires.push(wires);
    }
    Ok(out)
}

fn bytes_of(wires: &[bool], ports: &[u32]) -> Vec<u8> {
    ports
        .chunks_exact(8)
        .map(|b| {
            b.iter()
                .enumerate()
                .fold(0, |x, (i, &w)| x | (u8::from(wires[w as usize]) << i))
        })
        .collect()
}

#[test]
fn state_transition_uses_statement_digest() -> Result<()> {
    let cases: [(Digest, Digest); 5] = [
        ([0; 32], [0; 32]),
        ([0xff; 32], [0xff; 32]),
        (from_fn(|i| i as u8), from_fn(|i| 255 - i as u8)),
        (*blake3::hash(b"state").as_bytes(), [0; 32]),
        ([0; 32], *blake3::hash(b"input").as_bytes()),
    ];
    let mut s = Step::new(true, [0; 32]);
    for &(state, input) in &cases {
        s.statement = s.g.data(&input);
        let [before, after] = s.transition(state);
        assert_eq!(digest(&s.g, &before), state);
        assert_eq!(
            digest(&s.g, &after),
            *blake3::hash(&[state, input].concat()).as_bytes()
        );
    }
    // The same values on the wires of the compression table: the block
    // on its message hints and the hash on the wires the table computes.
    let stage = s.g.stages.swap_remove(s.h.full);
    assert_eq!(stage.calls.len(), cases.len() * stage.k.inputs.len());
    let ports = stage.k.inputs.clone();
    let mut w = Witness::new("transition", &[]);
    stage.emit(&mut w, &Assignments::Private(vec![s.g.values.clone()]));
    for (row, &(state, input)) in cases.iter().enumerate() {
        let wires = crate::tests::check_row(&w, 0, row as u64);
        assert_eq!(bytes_of(&wires, &ports[256..768]), [state, input].concat());
        assert_eq!(
            bytes_of(&wires, &ports[896..]),
            blake3::hash(&[state, input].concat()).as_bytes()
        );
    }
    Ok(())
}

#[test]
fn extension_witness_satisfies_its_generated_relation() -> Result<()> {
    let _lock = lock();
    let child = batch(&CpuEngine::new(), 1, PROFILE)?.pop().unwrap();
    let setup = DirectCircuit::product(PROFILE)?;
    let ([step, matrix], link) = extend(&setup, &HEAD, Some(&child))?;
    let (statements, next) = wire::extension(
        child_relation().vk_digest(),
        &HEAD,
        &child.statement,
        link,
        HEAD.program.unwrap(),
    )
    .unwrap();
    assert_eq!(
        [&step.statement[..192], &matrix.statement[..128]],
        [statements[0].as_slice(), statements[1].as_slice()]
    );

    assert_eq!(step.statement[64..96], next.step);
    assert_eq!(matrix.statement[64..96], next.matrix);
    let key = ChainKey::new(PROFILE)?;
    let batch = SplitKey::new(PROFILE)?;
    for (name, w, key, batch) in [
        ("step", &step, &key.step, &batch.step),
        ("matrix", &matrix, &key.matrix, &batch.matrix),
    ] {
        // The key is generated from the zero head with no child.
        assert_eq!(w.srel.vk_digest(), key.vk_digest, "{name}");
        assert_ne!(key.vk_digest, batch.vk_digest, "{name}");
        let t = w.srel.tables.last().unwrap();
        assert_eq!(
            t.public_ties as usize,
            8 * (if name == "step" { 192 } else { 128 }),
            "{name}"
        );
        let wires = super::super::super::tests::check_witness_and_bindings(w);
        let links = &w.srel.hotwire.as_ref().unwrap().bindings;
        eprintln!("extension {name}: {wires} wires, {} bindings", links.len());
        // Rows of the public table pin the child key. Every other public
        // wire is one end of a copy.
        let out = (w.srel.tables.len() - 1) as u16;
        let copied: u32 = links
            .iter()
            .map(|l| match *l {
                WireLink::Copy(_, b, n) if b.0 == out => u32::from(n),
                _ => 0,
            })
            .sum();
        assert_eq!(t.constraints.len(), 256, "{name}");
        assert_eq!(copied, t.public_ties - 256, "{name}");
    }
    Ok(())
}

// One public bit in each 32-byte field of a statement.
fn one_bit_per_field(statement: &[u8]) -> Vec<usize> {
    (0..statement.len() / 32)
        .map(|f| 256 * f + 37 * f + 5)
        .collect()
}

/// For every public field of both statements: the witness holds the
/// proved value on the public wires, the receipt carries the digest of a
/// claim that differs in one bit of that field, and the verifier is given
/// that claim. The statement-digest compare passes, so the rejection comes
/// from the tie between the public wire and the statement bit. The control
/// inside the helper proves and verifies the unchanged claim the same way.
#[test]
fn every_public_field_is_tied_to_the_statement() -> Result<()> {
    let _lock = lock();
    let child = batch(&CpuEngine::new(), 1, PROFILE)?.pop().unwrap();
    let setup = DirectCircuit::product(PROFILE)?;
    let ([step, matrix], _) = extend(&setup, &HEAD, Some(&child))?;
    for (w, fields) in [(step, 6), (matrix, 4)] {
        let bits = one_bit_per_field(&w.statement[..32 * fields]);
        assert_eq!(bits.len(), fields);
        reprove::assert_public_ties_bind(&w.srel, &w.statement, &w.streams(), &bits);
    }
    Ok(())
}

// The same rows with another public row on the output table.
struct Republish<'a> {
    inner: &'a dyn TableInputStream,
    words: Vec<u32>,
}

impl TableInputStream for Republish<'_> {
    fn total_rows(&self) -> u64 {
        self.inner.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        self.inner.fill_batch(start, n, public, hints);
        if n > 0 {
            assert_eq!((start, n), (0, 1));
            public[..self.words.len()].copy_from_slice(&self.words);
        }
    }
}

// Every row of every table under the scalar interpreter of the relation.
fn rows(w: &Witness) -> Vec<Vec<Vec<bool>>> {
    let streams = w.streams();
    (0..w.srel.tables.len())
        .map(|t| {
            (0..streams[t].total_rows())
                .map(|row| crate::tests::check_row(w, t, row))
                .collect()
        })
        .collect()
}

// The fixed links that these rows break, by index.
fn broken_links(srel: &SrelBundle, rows: &[Vec<Vec<bool>>]) -> Vec<usize> {
    let bits = |Port(t, r, w): Port, n: usize| &rows[t as usize][r as usize][w as usize..][..n];
    let links = &srel.hotwire.as_ref().unwrap().bindings;
    let holds = |link: &WireLink| match *link {
        WireLink::Copy(a, b, n) => bits(a, n.into()) == bits(b, n.into()),
        WireLink::Pin(a, n, v) => bits(a, n.into())
            .iter()
            .enumerate()
            .all(|(i, &bit)| bit == (v >> i & 1 != 0)),
        WireLink::Product {
            table,
            a,
            b,
            out,
            a_bits,
            b_bits,
        } => {
            let read = |row: &[bool], start: u32, n: u8| {
                (0..usize::from(n)).fold(0u64, |v, i| v | (u64::from(row[start as usize + i]) << i))
            };
            rows[table as usize].iter().all(|row| {
                read(row, a, a_bits) * read(row, b, b_bits) == read(row, out, a_bits + b_bits)
            })
        }
        _ => panic!("unexpected link"),
    };
    (0..links.len()).filter(|&i| !holds(&links[i])).collect()
}

/// The links behind the public wires. Field `f` of a statement is copied
/// from the circuit: the incoming chaining value (1), the outgoing one (2),
/// and in the step proof the state before (3) and the BLAKE3 output of the
/// transition (4). Here the public row and the statement agree on a value
/// that the circuit does not hold, so neither the statement digest nor a
/// public tie can object. Field 4 of the step proof is the case of a wrong
/// input: the published next state is the hash of the previous state and
/// another input than the one in the witness.
///
/// Expected to reject: the copies between that field and the circuit, and
/// nothing else. The scalar interpreter of the relation accepts every row,
/// including the public row with the changed value, and finds exactly
/// those copies broken. The prover then refuses the witness in its link
/// sumcheck, not at a row or a public bit, which it would report as an
/// invalid row.
/// Control: with the unchanged public row sent through the same wrapper,
/// no link is broken and the proof verifies.
///
/// No receipt of such a witness reaches the verifier here: the prover
/// checks its links before it sends anything, and a receipt made for
/// other link weights does not replay under these.
#[test]
fn public_values_are_copied_from_the_circuit() -> Result<()> {
    let _lock = lock();
    let cpu = CpuEngine::new();
    let child = batch(&cpu, 1, PROFILE)?.pop().unwrap();
    let setup = DirectCircuit::product(PROFILE)?;
    let ([step, matrix], _) = extend(&setup, &HEAD, Some(&child))?;
    for (name, w, fields) in [("step", step, 6), ("matrix", matrix, 4)] {
        let out = w.srel.tables.len() - 1;
        let table = &w.srel.tables[out];
        let mut rows = rows(&w);
        assert_eq!(broken_links(&w.srel, &rows), [0usize; 0], "{name}");
        let inner = w.streams();
        let prove = |statement: &[u8]| {
            let last = Republish {
                inner: inner[out],
                words: statement[..fields * 32]
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
            };
            let mut streams = inner.clone();
            streams[out] = &last;
            try_prove_relation_with_profile(
                &cpu,
                &w.srel,
                statement,
                &streams,
                PrivacyMode::ZkConstantTime,
                PROFILE,
            )
        };
        let proof = prove(&w.statement).map_err(|e| format!("control: {e:?}"))?;
        assert!(VerifierKey::from_srel(w.srel.clone()).verify(&w.statement, &proof));
        for f in 1..fields {
            let mut statement = w.statement.clone();
            if (name, f) == ("step", 4) {
                statement[128..160].copy_from_slice(&wire::combine(HEAD.state, [8; 32]));
            } else {
                statement[32 * f + 3] ^= 0x10;
            }
            // The public row with the changed value satisfies its own table.
            let public: Vec<_> = (0..table.public_ties as usize)
                .map(|i| statement[i / 8] >> (i % 8) & 1 != 0)
                .collect();
            rows[out][0] = table.checked_row(&public, &[]).expect("public row");
            let broken = broken_links(&w.srel, &rows);
            let first = 2 + 256 * f as u32;
            let links = &w.srel.hotwire.as_ref().unwrap().bindings;
            let of_field: Vec<_> = (0..links.len())
                .filter(|&i| {
                    matches!(links[i], WireLink::Copy(_, b, _)
                        if b.0 as usize == out && (first..first + 256).contains(&b.2))
                })
                .collect();
            assert!(!broken.is_empty(), "{name} field {f}");
            assert!(
                broken.iter().all(|i| of_field.contains(i)),
                "{name} field {f}"
            );
            let refused = prove(&statement).err();
            eprintln!(
                "{name} field {f}: copies {broken:?} of {of_field:?} broken, prover: {refused:?}"
            );
            // Not InvalidRow, which would be a row or a public bit.
            assert!(
                matches!(refused, Some(ProveError::Sumcheck)),
                "{name} field {f}"
            );
        }
    }
    Ok(())
}

#[test]
fn chain_of_three() -> Result<()> {
    let _lock = lock();
    let cpu = CpuEngine::new();
    let key = ChainKey::new(PROFILE)?;
    let children = batch(&cpu, 3, PROFILE)?;
    let a = run(&key, &children)?;
    let tip = *a.heads.last().unwrap();
    assert_eq!(tip.depth(), 3);
    let mut wrong = a.heads[1];
    wrong.depth += 1;
    assert_eq!(
        key.verify_extension(&wrong, a.tags[1], &a.extensions[1]),
        None
    );
    assert!(wire::extension(
        key.child_key,
        &Head { depth: 0, ..HEAD },
        &[1],
        [0; 32],
        [0; 32]
    )
    .is_none());
    assert!(wire::extension(
        key.child_key,
        &Head {
            depth: u64::MAX,
            ..HEAD
        },
        &[1],
        [0; 32],
        [0x44; 32]
    )
    .is_none());
    assert_eq!(key.verify_history(&a.tags, &a.extensions), Some(tip));

    // One relation at every position, hence the same active wires.
    assert!(a.wires.iter().all(|w| w == &a.wires[0]));
    let size = |e: &Extension| (e.step_proof.len() + e.matrix_proof.len()) as f64;
    for e in &a.extensions {
        assert!((size(e) / size(&a.extensions[0]) - 1.0).abs() < 0.02);
    }

    // The statement is derived from the head, the tag and the extension.
    // Under any other head or tag the verifier derives another statement,
    // so the receipts of extension 2 do not apply. The two tests above
    // show that the fields of that statement bind the circuit.
    let e = &a.extensions[1];
    assert_eq!(
        key.verify_extension(&a.heads[1], a.tags[1], e),
        Some(a.heads[2])
    );
    for other in [a.heads[0], a.heads[2], HEAD] {
        assert_eq!(key.verify_extension(&other, a.tags[1], e), None);
    }
    for tag in [a.tags[0], a.tags[1] ^ 4, a.tags[1] ^ 1] {
        assert_eq!(key.verify_extension(&a.heads[1], tag, e), None);
    }
    // No digest of a head or of an extension is free.
    for field in 0..5 {
        let mut head = a.heads[1];
        let mut bad = e.clone();
        *[
            &mut head.step,
            &mut head.matrix,
            &mut head.state,
            &mut bad.link,
            &mut bad.state,
        ][field] = [0xAA; 32];
        assert_eq!(
            key.verify_extension(&head, a.tags[1], &bad),
            None,
            "field {field}"
        );
        if field >= 3 {
            let history = [a.extensions[0].clone(), bad, a.extensions[2].clone()];
            assert_eq!(key.verify_history(&a.tags, &history), None);
        }
    }
    let swapped = Extension {
        step_proof: e.matrix_proof.clone(),
        matrix_proof: e.step_proof.clone(),
        ..*e
    };
    assert_eq!(key.verify_extension(&a.heads[1], a.tags[1], &swapped), None);

    // Histories: reordered, shortened at either end or in the middle.
    let pick = |order: &[usize]| {
        let tags: Vec<_> = order.iter().map(|&i| a.tags[i]).collect();
        let extensions: Vec<_> = order.iter().map(|&i| a.extensions[i].clone()).collect();
        key.verify_history(&tags, &extensions)
    };
    assert_eq!(pick(&[0, 1]), Some(a.heads[2]));
    assert_eq!(pick(&[]), Some(Head::GENESIS));
    for order in [
        &[1, 0, 2][..],
        &[0, 2, 1],
        &[0, 2],
        &[1, 2],
        &[2],
        &[0, 0],
        &[0, 1, 1],
    ] {
        assert_eq!(pick(order), None, "{order:?}");
    }
    assert_eq!(key.verify_history(&a.tags[..2], &a.extensions), None);

    // A second chain over the same children in another order. Each of
    // its extensions verifies in its own history and in no place of the first.
    let b = run(&key, &[children[1].clone(), children[0].clone()])?;
    assert_eq!(key.verify_history(&b.tags, &b.extensions), Some(b.heads[2]));
    assert_ne!(b.heads[2], a.heads[2]);
    for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)] {
        let mut tags = a.tags.clone();
        let mut extensions = a.extensions.clone();
        tags[i] = b.tags[j];
        extensions[i] = b.extensions[j].clone();
        let got = key.verify_history(&tags, &extensions);
        assert_eq!(got, None, "extension {j} of the second chain at place {i}");
    }
    Ok(())
}

#[test]
#[ignore = "sixteen extensions for the measurement table"]
fn chain_of_sixteen() -> Result<()> {
    let _lock = lock();
    let key = ChainKey::new(PROFILE)?;
    let children = batch(&CpuEngine::new(), 16, PROFILE)?;
    let a = run(&key, &children)?;
    assert!(a.wires.iter().all(|w| w == &a.wires[0]));
    let t = Instant::now();
    let tip = key.verify_history(&a.tags, &a.extensions);
    eprintln!(
        "HISTORY extensions=16 verify_ms={:.1}",
        t.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(tip, a.heads.last().copied());
    Ok(())
}

#[test]
fn depth_rows_check_genesis_increment_and_overflow() {
    for (depth, next, previous, pad, valid) in [
        (0u64, 1u64, 0, 0, true),
        (0, 1, 1, 0, false),
        (1, 2, 255, 0, true),
        (7, 9, 1, 0, false),
        (7, 8, 1, 1, false),
        (u64::MAX, 0, 1, 0, false),
    ] {
        let mut g = Graph::new(true, SlotProduct::Ntt16);
        let mut heights = [pad; 32];
        heights[..8].copy_from_slice(&depth.to_le_bytes());
        heights[8..16].copy_from_slice(&next.to_le_bytes());
        let prev = g.data(&[previous; 64]);
        depth_stage(&mut g, heights, &prev);
        let mut w = Witness::new("depth", &[]);
        g.stages
            .pop()
            .unwrap()
            .emit(&mut w, &Assignments::Private(vec![g.values]));
        let t = &w.srel.tables[0];
        let mut hints = vec![0; t.num_hints as usize];
        w.streams()[0].fill_batch(0, 1, &mut [], &mut hints);
        let bits: Vec<_> = hints.into_iter().map(|v| v == 1).collect();
        assert_eq!(
            t.checked_row(&[], &bits).is_some(),
            valid,
            "depth {depth} -> {next}"
        );
    }
}
