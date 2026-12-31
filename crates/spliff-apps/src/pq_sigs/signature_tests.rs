use super::*;
use spliff_core::{PrivacyMode, SpliffProof};
use spliff_verify::VerifierKey;

fn public_key(w: &Witness, (key, statement): (SrelBundle, Vec<u8>)) -> VerifierKey {
    assert!(key == w.srel);
    assert_eq!(statement, w.statement);
    let decoded = SrelBundle::decode(&key.encode()).expect("signature .srel");
    assert!(decoded == key);
    let counts = w
        .streams()
        .iter()
        .map(|s| s.total_rows() as usize)
        .collect();
    assert!(spliff_verify::b4_folded::bundle_layout(&decoded, counts, &statement, false).is_some());
    VerifierKey::from_srel(decoded)
}

fn receipt(w: Witness, vk: VerifierKey, bad_bit: usize) -> Result<()> {
    let proof = spliff_prover::try_prove_relation(
        &spliff_cpu::composite::CompositeEngine::new(4),
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkConstantTime,
    )
    .map_err(|e| format!("{} proof {e:?}", w.srel.name))?;
    assert!(vk.verify(&w.statement, &proof));
    let mut wrong = w.statement.clone();
    wrong[bad_bit / 8] ^= 1 << (bad_bit % 8);
    assert!(!vk.verify(&wrong, &proof));
    let mut forged = SpliffProof::from_bytes(&proof).unwrap();
    eprintln!(
        "{} receipt {} bytes, columns {}",
        w.srel.name,
        proof.len(),
        forged.columns
    );
    forged.sumcheck_rounds[0].0 .0[0] ^= 1;
    assert!(!vk.verify(&w.statement, &forged.to_bytes()));
    Ok(())
}

#[test]
fn shake_known_answer() -> Result<()> {
    use fips205::{
        slh_dsa_shake_128s::PublicKey,
        traits::{SerDes, Verifier},
    };
    use sha3::{
        digest::{ExtendableOutput, Update},
        Shake256,
    };
    let mut data = shake_slh::generate(1)?;
    let pk = PublicKey::try_from_bytes(data[..32].try_into()?)?;
    assert!(pk.verify(&data[32..64], data[64..].try_into()?, &[]));
    // FIPS 205 section 11.1, deterministic R = PRF_msg(SK.prf, PK.seed, M').
    let mut h = Shake256::default();
    h.update(&[1; 16]);
    h.update(&data[..16]);
    h.update(&[0, 0]);
    h.update(&data[32..64]);
    let mut r = [0; 16];
    h.finalize_xof_into(&mut r);
    assert_eq!(data[64..80], r);
    assert_eq!(
        blake3::hash(&data).to_hex().as_str(),
        "1aea0087088138c4dcc27287bfea78495e112a0cac4559e8b32ada1c74deb82e"
    );
    let w = tree_batch(shake_slh::NAME, &data, Some(1))?;
    public_key(&w, tree_relation(shake_slh::NAME, &data[..64])?);
    let mut rows = tests::evaluate_rows(&w);
    assert!(tests::linked(&w.srel, &rows));
    rows[0][0][1602] ^= true;
    assert!(!w.srel.tables[0].check_assignment(&rows[0][0]));
    drop(rows);
    drop(w);
    // Exercise the large-batch table split with a single known signature.
    let split =
        shake_slh::assemble_tables(data[..64].to_vec(), vec![shake_slh::record(&data)?], false);
    let mut rows = tests::evaluate_rows(&split);
    assert!(tests::linked(&split.srel, &rows));
    rows[2][1][2] ^= true;
    assert!(!tests::linked(&split.srel, &rows));
    drop(rows);
    for i in [0, 16, 32, 64, 80, 96, 2992, 3552, 7919] {
        data[i] ^= 1;
        assert!(shake_slh::record(&data).is_err(), "accepted mutation {i}");
        data[i] ^= 1;
    }
    Ok(())
}

#[test]
fn shake_two_records() -> Result<()> {
    let w = batch(shake_slh::NAME, None, Some(2))?;
    assert_ne!(w.statement[32], w.statement[96]);
    public_key(&w, tree_relation(shake_slh::NAME, &w.statement[..128])?);
    for (id, s) in w.streams().iter().enumerate() {
        let t = &w.srel.tables[id];
        let start = s.total_rows() / 2 - 1;
        let mut public = vec![0; 2 * t.public_ties.div_ceil(32) as usize];
        let mut hints = vec![!0; t.num_hints as usize];
        s.fill_batch(start, 2, &mut public, &mut hints);
        for lane in 0..2 {
            let expected = crate::tests::check_row(&w, id, start + lane);
            let mut eval = t.row_evaluator().unwrap();
            assert_eq!(
                eval.evaluate_packed(&public, &hints, 2, lane as usize)
                    .unwrap(),
                expected
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "full single-signature SHAKE receipt can exceed 25 seconds on CPU"]
fn shake_receipt() -> Result<()> {
    let w = batch(shake_slh::NAME, None, Some(1))?;
    let vk = public_key(&w, tree_relation(shake_slh::NAME, &w.statement[..64])?);
    receipt(w, vk, 256)
}

#[test]
fn ed25519_single() -> Result<()> {
    let mut data = standalone::generate_ed25519(1)?;
    let w = batch("ed25519", None, Some(1))?;
    let vk = public_key(&w, ed25519_relation(&data[..64])?);
    data[96] ^= 1;
    assert!(ed25519_batch(&data).is_err());
    data[96..].fill(255);
    assert!(ed25519_batch(&data).is_err());
    data[..32].fill(0);
    assert!(ed25519_relation(&data[..64]).is_err());
    receipt(w, vk, 0)
}

#[test]
fn ed25519_pair() -> Result<()> {
    let mut data = standalone::generate_ed25519(2)?;
    let w = ed25519_batch(&data)?;
    let mut public = [&data[..64], &data[128..192]].concat();
    let vk = public_key(&w, ed25519_relation(&public)?);
    public[64] ^= 1;
    assert!(ed25519_relation(&public).is_err());
    data[160] ^= 1;
    assert!(ed25519_batch(&data).is_err());
    receipt(w, vk, 256)
}

#[test]
fn quorum_known_answer() -> Result<()> {
    let mut data = *standalone::CERTIFICATE;
    let w = batch("bls12-381-quorum", None, None)?;
    public_key(&w, bls12_381_quorum_relation(&data[..124])?);
    let table = |name| w.srel.tables.iter().position(|t| t.name == name).unwrap();
    assert_eq!(w.srel.tables[table("votor_quorum")].public_ties, 644);
    assert_eq!(
        crate::tests::check_row(&w, 0, 0)[2..646]
            .iter()
            .filter(|&&b| b)
            .count(),
        426
    );
    crate::tests::check_row(&w, table("votor_certificate"), 0);
    // Sign flip is another valid subgroup point, but fails the pairing.
    data[124] ^= 32;
    assert!(bls12_381_quorum(&data).is_err());
    data[124] ^= 32;
    data[0] ^= 4;
    assert!(bls12_381_quorum(&data).is_err());
    data[..81].fill(0);
    assert!(bls12_381_quorum(&data).is_err());
    assert!(bls12_381_quorum_relation(&data[..124]).is_err());
    Ok(())
}

#[test]
#[ignore = "full single-certificate pairing receipt can exceed 25 seconds on CPU"]
fn quorum_receipt() -> Result<()> {
    let w = batch("bls12-381-quorum", None, Some(1))?;
    let vk = public_key(
        &w,
        bls12_381_quorum_relation(&standalone::CERTIFICATE[..124])?,
    );
    receipt(w, vk, 644 + 9 * 8)
}

// Inspect the public schedule without generating signatures or running a proof.
#[test]
fn aggregation_layouts() -> Result<()> {
    use spliff_verify::{b4_folded, folded::FoldedLayout};
    for (name, n, size) in [
        (shake_slh::NAME, 2, 64),
        (shake_slh::NAME, 8, 64),
        (shake_slh::NAME, 32, 64),
        (shake_slh::NAME, 64, 64),
        (shake_slh::NAME, 128, 64),
        (shake_slh::NAME, 192, 64),
        ("slh-dsa-64", 64, 64),
        ("leanxmss-blake3", 1300, 68),
        ("leanxmss-blake3", 1408, 68),
        ("leanxmss-sha256", 1300, 68),
        ("leanxmss-sha256", 1408, 68),
        ("ml-dsa-44", 64, 1344),
        ("ml-dsa-44", 256, 1344),
    ] {
        let public = vec![0; n * size];
        let (s, stmt) = if name == "ml-dsa-44" {
            ml_dsa44_preprocess(&public)?
        } else {
            tree_relation(name, &public)?
        };
        let rows: Vec<_> = stmt[stmt.len() - 8 * s.tables.len()..]
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
            .collect();
        let links = &s.hotwire.as_ref().unwrap().bindings;
        if name == shake_slh::NAME {
            assert!(links.len() < 7600);
            assert_eq!(rows.iter().sum::<usize>(), n * (shake_slh::ROWS + 1));
        }
        let expanded: usize = links.iter().map(|l| usize::from(l.repetitions())).sum();
        let bits: usize = s
            .tables
            .iter()
            .zip(&rows)
            .map(|(t, n)| *n * t.num_wires as usize)
            .sum();
        let tables: Vec<_> = s
            .tables
            .iter()
            .map(|t| {
                (
                    &t.name,
                    t.num_wires,
                    t.num_hints,
                    t.constraints.len(),
                    t.onehot_chunks.len(),
                )
            })
            .collect();
        eprintln!(
            "{name} {n} {rows:?} {tables:?} links={} expanded={expanded} bits={bits}",
            links.len()
        );
        let (layout, shapes) = b4_folded::bundle_layout(&s, rows, &stmt, false).unwrap();
        let folded = FoldedLayout::with_shapes(&s, &layout, Some(&shapes), 0).unwrap();
        eprintln!(
            "{name} {n} k={} w0={} panels={:?}",
            folded.k, folded.w0_total, folded.p_cnt
        );
    }
    Ok(())
}
