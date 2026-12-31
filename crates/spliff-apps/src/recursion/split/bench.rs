//! Release-only fixtures. The verifier process receives the expected
//! statement tags and independently built keys, never the child proofs.
use super::*;
use serde_json::json;
use spliff_cpu::CpuEngine;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const PROFILE: TerminalProfile = TerminalProfile::CompactZk;

fn output() -> Result<PathBuf> {
    Ok(PathBuf::from(std::env::var("SPLIFF_RECURSION_DIR")?))
}

// The two proofs of a split case: an ordered batch, or one extension
// with the head it extends.
enum Pair<'a> {
    Batch(&'a BatchReceipt),
    Extension(&'a Head, &'a Extension),
}

fn save(
    name: &str,
    tags: &[u8],
    started: Instant,
    proof: &[u8],
    split: Option<Pair>,
) -> Result<()> {
    let ms = started.elapsed().as_secs_f64() * 1e3;
    let dir = output()?.join(name);
    fs::create_dir_all(&dir)?;
    fs::write(dir.join("tags"), tags)?;
    let vk = child_relation().vk_digest();
    fs::write(dir.join("child-key"), vk)?;
    let mut wires = vec![];
    let mut sizes = vec![];
    let mut expanded = vec![];
    let mut lengths = vec![];
    let mut emit = |i: usize, k: &VerifierKey, b: &[u8]| -> Result<()> {
        let p = SpliffProof::from_bytes(b).ok_or("malformed outer proof")?;
        assert_eq!(p.vk_digest, k.vk_digest);
        assert_eq!(p.tables.len(), k.srel.tables.len());
        let bits = k
            .srel
            .tables
            .iter()
            .zip(&p.tables)
            .map(|(t, row)| u64::from(t.num_wires) * row.active_rows)
            .sum::<u64>();
        let program = match (&split, i) {
            (None, _) => key::Program::Direct(SlotProduct::Ntt16),
            (Some(Pair::Batch(_)), 0) => key::Program::Step,
            (Some(Pair::Batch(_)), _) => key::Program::Matrix,
            (Some(Pair::Extension(..)), 0) => key::Program::ChainStep,
            (Some(Pair::Extension(..)), _) => key::Program::ChainMatrix,
        };
        let data = program.encode(tags.len(), PROFILE, k.vk_digest)?;
        expanded.push(k.srel.encode().len());
        sizes.push(data.len());
        wires.push(bits);
        lengths.push(b.len());
        fs::write(dir.join(format!("{i}.srel")), data)?;
        fs::write(dir.join(format!("{i}.bin")), b)?;
        Ok(())
    };
    let extra = match &split {
        Some(Pair::Batch(r)) => {
            let key = SplitKey::for_batch(tags.len(), PROFILE)?;
            assert!(key.verify_batch(tags, r), "{name} did not verify");
            let meta = r.links.as_flattened();
            fs::write(dir.join("links"), meta)?;
            emit(0, &key.step, proof)?;
            emit(1, &key.matrix, &r.acc_proof)?;
            meta.len()
        }
        Some(Pair::Extension(head, e)) => {
            let key = ChainKey::new(PROFILE)?;
            assert!(
                key.verify_extension(head, tags[0], e).is_some(),
                "{name} did not verify"
            );
            let meta = [
                e.link,
                e.state,
                head.step,
                head.matrix,
                head.state,
                head.heights().unwrap(),
            ]
            .concat();
            fs::write(dir.join("links"), &meta)?;
            let [step, matrix] = key.into_keys();
            emit(0, &step, proof)?;
            emit(1, &matrix, &e.matrix_proof)?;
            meta.len()
        }
        None => {
            let key = VerifierKey::from_srel(relation(tags.len(), PROFILE, SlotProduct::Ntt16)?);
            emit(0, &key, proof)?;
            0
        }
    };
    let record = json!({
        "name":name, "n":tags.len(), "threads":rayon::current_num_threads(), "prove_ms":ms,
        "wires":wires, "srel":sizes, "expanded":expanded, "proof":lengths, "extra":extra
    });
    eprintln!("{record}");
    fs::write(dir.join("record.json"), record.to_string())?;
    Ok(())
}

#[test]
#[ignore = "build real direct, split and chain extension fixtures for the release benchmark"]
fn fixtures() -> Result<()> {
    let _guard = super::super::tests::lock();
    let cpu = CpuEngine::new();
    let children = batch(&cpu, 3, PROFILE)?;
    let tags: Vec<_> = children.iter().map(|c| c.statement[0]).collect();
    let t = Instant::now();
    let w = aggregate_proofs(&children[..2], PROFILE, SlotProduct::Ntt16)?;
    let proof = try_prove_relation_with_profile(
        &cpu,
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::default(),
        PROFILE,
    )
    .map_err(|e| format!("direct proof failed ({e:?})"))?;
    drop(w);
    save("direct", &tags[..2], t, &proof, None)?;
    let t = Instant::now();
    let r = prove_batch(&cpu, &children[..2], PROFILE)?;
    save("split", &tags[..2], t, &r.step_proof, Some(Pair::Batch(&r)))?;
    let mut chain = Chain::new(PROFILE)?;
    for (i, c) in children.iter().enumerate() {
        let head = *chain.head();
        let t = Instant::now();
        let e = chain.advance(&cpu, c)?;
        save(
            &format!("extension{}", i + 1),
            &tags[i..=i],
            t,
            &e.step_proof,
            Some(Pair::Extension(&head, &e)),
        )?;
    }
    Ok(())
}

fn verify_case(dir: &Path) -> Result<()> {
    let tags = fs::read(dir.join("tags"))?;
    let vk: Digest = fs::read(dir.join("child-key"))?.try_into().unwrap();
    assert_eq!(vk, child_relation().vk_digest());
    let meta = if dir.join("links").exists() {
        fs::read(dir.join("links"))?
    } else {
        vec![]
    };
    let count = if meta.is_empty() { 1 } else { 2 };
    let mut data = vec![];
    let mut proofs = vec![];
    for i in 0..count {
        data.extend(fs::read(dir.join(format!("{i}.srel")))?);
        proofs.push(fs::read(dir.join(format!("{i}.bin")))?);
    }
    let start = Instant::now();
    let keys = key::decode_receipt_keys(&data).ok_or("bad relation")?;
    assert_eq!(keys.len(), count);
    let verify = |tags: &[u8], proofs: &[Vec<u8>]| {
        if count == 1 {
            let d = tags.iter().fold([0; 32], |d, &tag| {
                wire::combine(d, *blake3::hash(&[tag]).as_bytes())
            });
            key::framed_statement(&keys[0].srel, &[vk, d].concat())
                .is_some_and(|s| keys[0].verify_with_profile(&s, &proofs[0], PROFILE))
        } else {
            let (d, tail) = meta.as_chunks::<32>();
            assert!(tail.is_empty());
            let keys = [&keys[0], &keys[1]];
            let proofs = [proofs[0].as_slice(), &proofs[1]];
            if d.len() == tags.len() {
                return wire::verify_split(keys, PROFILE, vk, tags, d, proofs);
            }
            // One extension: link, state after, then the head it extends.
            let &[link, state, step, matrix, before, heights] = d else {
                return false;
            };
            let depth = u64::from_le_bytes(heights[..8].try_into().unwrap());
            let head = Head {
                depth,
                program: (depth != 0).then_some(keys[0].vk_digest),
                step,
                matrix,
                state: before,
            };
            head.heights() == Some(heights)
                && tags.len() == 1
                && wire::verify_extension(keys, PROFILE, vk, &head, &tags[..1], link, state, proofs)
                    .is_some()
        }
    };
    assert!(verify(&tags, &proofs));
    let first_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut samples = [0.; 3];
    for ms in &mut samples {
        let t = Instant::now();
        assert!(verify(&tags, &proofs));
        *ms = t.elapsed().as_secs_f64() * 1e3;
    }
    samples.sort_by(f64::total_cmp);
    let mut bad = tags.clone();
    bad[0] ^= 2;
    assert!(!verify(&bad, &proofs));
    let len = proofs.iter().map(Vec::len).sum::<usize>();
    for i in 0..25 {
        let pos = (len - 1) * i / 24;
        let (p, j) = if pos < proofs[0].len() {
            (0, pos)
        } else {
            (1, pos - proofs[0].len())
        };
        proofs[p][j] ^= 1 << (i % 8);
        assert!(!verify(&tags, &proofs), "accepted change {i}");
        proofs[p][j] ^= 1 << (i % 8);
    }
    fs::write(
        dir.join("native.json"),
        json!({"ms":samples[1],"first_ms":first_ms,"rejected":25}).to_string(),
    )?;
    eprintln!(
        "{:?} native ms {:?}, 25/25 rejected",
        dir.file_name().unwrap(),
        samples
    );
    Ok(())
}

#[test]
#[ignore = "run in one pinned CPU process against the saved release fixtures"]
fn native() -> Result<()> {
    assert_eq!(rayon::current_num_threads(), 1);
    for name in ["direct", "split", "extension1", "extension2", "extension3"] {
        verify_case(&output()?.join(name))?;
    }
    Ok(())
}
