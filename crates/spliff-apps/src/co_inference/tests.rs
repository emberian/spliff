use super::*;
use spliff_verify::VerifierKey;

fn run(n: usize, profile: TerminalProfile) -> Result<(ModelCommitment, CoInferenceReceipt)> {
    let bank = Checkpoint::in_tree();
    let mut s = CoInferenceSession::new(&bank, profile)?;
    let size = s.buffer_bytes();
    for i in 0..n {
        s.push_token(bank.step((i % VOCAB) as u8)?)?;
        assert_eq!(s.tokens(), i + 1);
        assert_eq!(s.buffer_bytes(), size);
        assert_eq!(s.sealed_tokens(), (i + 1) / EPOCH_SIZE * EPOCH_SIZE);
    }
    assert!(size < 64 << 20);
    let vk = ModelCommitment::from_bytes(&bank.model_vk().to_bytes())?;
    let r = s.seal(&bank, profile)?;
    drop(bank);
    let proof = SpliffProof::from_bytes(&r.receipt_bytes).unwrap();
    assert!(!proof.needs_replay());
    assert!(r.receipt_bytes.len() < MAX_RECEIPT);
    assert_eq!(proof.tables[0].active_rows, n as u64);
    assert_eq!(proof.tables[0].num_panels, n.div_ceil(EPOCH_SIZE) as u32);
    let header = VerifierKey::from_srel(crate::Witness::new("header", &[]).srel);
    assert!(header.masks_transcript(&r.receipt_bytes));
    assert!(verify_co_inference(
        &vk,
        &r.statement,
        &r.receipt_bytes,
        profile
    ));
    Ok((vk, r))
}

#[test]
fn stream_64() -> Result<()> {
    run(64, TerminalProfile::CompactZk)?;
    Ok(())
}

#[test]
fn stream_1024() -> Result<()> {
    run(1024, TerminalProfile::ZeroAbortZk)?;
    Ok(())
}

#[test]
fn stream_4096() -> Result<()> {
    run(4096, TerminalProfile::StatisticalLhlZk)?;
    Ok(())
}

#[test]
fn speculative_rollback_and_pauses() -> Result<()> {
    let bank = Checkpoint::in_tree();
    let p = TerminalProfile::CompactZk;
    let mut s = CoInferenceSession::new(&bank, p)?;
    assert!(s.flush_epoch().is_err());
    assert!(s.rollback_to(1).is_err());
    for _ in 0..132 {
        s.push_token(bank.step(7)?)?;
    }
    s.rollback_to(63)?;
    for _ in 0..4 {
        s.push_token(bank.step(1)?)?;
    }
    let e = s.flush_epoch()?;
    assert_eq!(e.tokens, 67);
    assert_eq!(e.index, 0);
    assert!(s.planes.as_flattened().iter().all(|&w| w == 0));
    assert!(s.rollback_to(66).is_err());
    s.push_token(bank.step(2)?)?;
    s.rollback_to(67)?;
    s.push_token(bank.step(3)?)?;
    let r = s.seal(&bank, p)?;
    let mut first = Vec::new();
    for id in std::iter::repeat_n(7, 63).chain([1; 4]) {
        first.push((id, bank.step(id)?.output_id));
    }
    let last = [(3, bank.step(3)?.output_id)];
    let mut expected = encode_statement(bank.model_vk(), &[&first, &last])?;
    assert_eq!(r.statement, expected);
    assert!(verify_co_inference(
        bank.model_vk(),
        &expected,
        &r.receipt_bytes,
        p
    ));
    first.extend(last);
    let merged = encode_statement(bank.model_vk(), &[&first])?;
    assert!(!verify_co_inference(
        bank.model_vk(),
        &merged,
        &r.receipt_bytes,
        p
    ));
    assert!(encode_statement(bank.model_vk(), &[&[(8, 0)]]).is_err());
    assert!(encode_statement(bank.model_vk(), &[&[]]).is_err());
    expected[40] = 66;
    assert!(!verify_co_inference(
        bank.model_vk(),
        &expected,
        &r.receipt_bytes,
        p
    ));
    Ok(())
}

#[test]
fn rejects_inconsistent_trace_without_advancing() -> Result<()> {
    let bank = Checkpoint::in_tree();
    let p = TerminalProfile::CompactZk;
    let mut s = CoInferenceSession::new(&bank, p)?;
    for i in 0..8 {
        let mut step = bank.step(5)?;
        match i {
            0 => step.layers[0].x[0] ^= 1,
            1 => step.layers[1].y[5] ^= 1,
            2 => step.layers[1].winners.swap(0, 1),
            3 => step.layers[0].cut += 1,
            4 => step.layers[1].margins[2] ^= 1,
            5 => step.output_id ^= 1,
            6 => step.input_id = 255,
            _ => step.layers.clear(),
        }
        assert!(s.push_token(step).is_err());
        assert_eq!(s.tokens(), 0);
    }
    for _ in 0..64 {
        s.push_token(bank.step(1)?)?;
    }
    s.planes[2][0] ^= 1;
    assert!(s.flush_epoch().is_err());
    assert_eq!(s.sealed_tokens(), 0);
    s.planes[2][0] ^= 1;
    s.columns[1].as_mut().unwrap()[0][0] ^= 1;
    assert!(s.flush_epoch().is_err());
    assert!(s.seal(&bank, TerminalProfile::ZeroAbortZk).is_err());
    assert!(CoInferenceSession::new(&bank, p)?.seal(&bank, p).is_err());
    assert!(CoInferenceSession::new(&bank, TerminalProfile::CoSpliffZk).is_err());
    Ok(())
}

#[test]
fn randomized_root_and_stage_binding() -> Result<()> {
    let profile = TerminalProfile::CompactZk;
    let bank = Checkpoint::in_tree();
    let sample = || -> Result<_> {
        let mut s = CoInferenceSession::new(&bank, profile)?;
        s.push_token(bank.step(1)?)?;
        let candidate: Vec<u8> = s.row(1).iter().flat_map(|x| x.to_le_bytes()).collect();
        let img: Vec<u8> = s.columns[1]
            .as_ref()
            .unwrap()
            .as_flattened()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let r = s.seal(&bank, profile)?;
        let proof = SpliffProof::from_bytes(&r.receipt_bytes).unwrap();
        assert!(verify_co_inference(
            bank.model_vk(),
            &r.statement,
            &r.receipt_bytes,
            profile
        ));
        for secret in [candidate, img] {
            let digest = blake3::hash(&secret);
            assert!(!r
                .receipt_bytes
                .windows(32)
                .any(|w| w == digest.as_bytes() || w == &secret[..32]));
        }
        Ok(proof)
    };
    let a = sample()?;
    let b = sample()?;
    assert_eq!(a.statement_digest, b.statement_digest);
    assert_ne!(a.root_commitment, b.root_commitment);
    assert_ne!(a.tables[0].stage1_digest, b.tables[0].stage1_digest);
    assert_ne!(a.sumcheck_rounds, b.sumcheck_rounds);
    Ok(())
}

#[test]
fn pinned_submatrix_key() -> Result<()> {
    use sha2::{Digest, Sha256};
    let bytes = include_bytes!("../../fixtures/qwen4/ud-submatrix.pub");
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "1f29d46f561c91a90322fecc55f96fc76979c5b7a376a2bce4f640723a9e6496"
    );
    let key = ModelCommitment::from_bytes(bytes)?;
    assert_eq!(key.layers(), 1);
    assert_eq!(key.to_bytes(), bytes.as_slice());
    Ok(())
}

#[test]
fn rejects_mutations_and_wrong_public_inputs() -> Result<()> {
    let p = TerminalProfile::CompactZk;
    let (key, r) = run(1, p)?;
    let mut bytes = r.receipt_bytes.clone();
    for i in 0..25 {
        let at = i * (bytes.len() - 1) / 24;
        bytes[at] ^= 1 << (i % 8);
        assert!(
            !verify_co_inference(&key, &r.statement, &bytes, p),
            "mutation {i}"
        );
        bytes[at] = r.receipt_bytes[at];
    }
    for n in [0, 7, 80, bytes.len() - 1] {
        assert!(!verify_co_inference(&key, &r.statement, &bytes[..n], p));
    }
    let mut altered = SpliffProof::from_bytes(&bytes).unwrap();
    altered.sumcheck_rounds.last_mut().unwrap().1 .0[6] ^= 1; // V suffix
    assert!(!verify_co_inference(
        &key,
        &r.statement,
        &altered.to_bytes(),
        p
    ));
    assert!(!verify_co_inference(
        &key,
        &r.statement,
        &bytes,
        TerminalProfile::ZeroAbortZk
    ));
    let mut wrong = r.statement;
    for i in [0, 10, 40, 42] {
        wrong[i] ^= 8;
        assert!(!verify_co_inference(&key, &wrong, &bytes, p));
        wrong[i] ^= 8;
    }
    let mut encoded = key.to_bytes();
    encoded[60] ^= 1;
    assert!(!verify_co_inference(
        &ModelCommitment::from_bytes(&encoded)?,
        &wrong,
        &bytes,
        p
    ));
    encoded[42..50].copy_from_slice(&P60.to_le_bytes());
    assert!(ModelCommitment::from_bytes(&encoded).is_err());
    bytes.push(0);
    assert!(!verify_co_inference(&key, &wrong, &bytes, p));
    Ok(())
}

#[test]
fn stable_router_cutoff_and_ties() {
    let y = [0; Y];
    let (winners, cut, margins) = route(&y);
    assert_eq!(winners, [0, 1]);
    assert_eq!(cut, -1);
    for (e, m) in margins.into_iter().enumerate() {
        let b = i32::from(winners.contains(&(e as u8)));
        let m = m as i32;
        assert_eq!(
            EXPERTS as i32 * y[e] - e as i32 - cut,
            b * (2 * m + 1) - m - 1
        );
    }
}
