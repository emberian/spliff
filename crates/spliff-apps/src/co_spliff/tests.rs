use super::*;
use crate::hashes;
use spliff_core::wire::{CO_SPLIFF_SIZE_LIMIT, TIES};
use spliff_core::{BitSliceOp::*, SpliffProof, TerminalProfile};
use spliff_verify::{
    sumcheck::{bank_width, MASK_RINGS},
    VerifierKey,
};

mod response;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fault {
    None,
    Half,
    Predicate,
    Outside,
}

thread_local! {
    pub(super) static FAULT: std::cell::Cell<Fault> = const { std::cell::Cell::new(Fault::None) };
    pub(super) static RESPONSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn cheating_aborts_before_response_or_receipt() -> Result<()> {
    let w = crate::contract("spl", 1)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    for (fault, stage, opened) in [
        (Fault::Half, "daBit", 0),
        (Fault::Predicate, "predicate", 0),
        (Fault::Outside, "inner box", 1),
    ] {
        RESPONSES.set(0);
        FAULT.set(fault);
        let result = prove_rep3(&vk, &w.statement, share_hints(&w)?);
        FAULT.set(Fault::None);
        let error = result.err().expect("receipt on corruption").to_string();
        assert!(error.contains("cheating") && error.contains(stage), "{error}");
        assert_eq!(RESPONSES.get(), opened, "{stage}");
    }
    Ok(())
}

const SINGLE_PROVER: [TerminalProfile; 4] = [
    TerminalProfile::CompactZk,
    TerminalProfile::ZeroAbortZk,
    TerminalProfile::StatisticalLhlZk,
    TerminalProfile::StatisticalLhlZk72,
];

#[test]
fn rep3_produces_valid_tag_5_receipt_and_rejects_other_tags_and_25_tampers() -> Result<()> {
    // REP3 opens a direct row. Use the public transfer with private
    // carries so this test is independent of the shielded note format.
    let w = crate::contract("spl", 1)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let receipt = prove_rep3(&vk, &w.statement, share_hints(&w)?)?;
    let mut bytes = receipt.proof;
    let p = SpliffProof::from_bytes_co_spliff(&bytes).unwrap();
    assert_eq!(p.columns, 1);
    assert_eq!(p.profile, TerminalProfile::CoSpliffZk);
    assert_eq!(p.profile as u8, 5);
    assert_eq!(p.to_bytes(), bytes);
    assert!(vk.verify_co_spliff(&w.statement, &bytes));
    assert!(vk.verify_with_profile(&w.statement, &bytes, TerminalProfile::CoSpliffZk));
    // The ordinary parser and verifier do not accept the three-party tag.
    assert!(SpliffProof::from_bytes(&bytes).is_none());
    assert!(SpliffProof::profile_from_bytes(&bytes).is_none());
    assert!(!vk.verify(&w.statement, &bytes));
    assert!(!vk.verify_single_table(&w.statement, &bytes));
    assert_eq!(bytes[8 + 64], 5);
    for profile in SINGLE_PROVER {
        assert!(!vk.verify_with_profile(&w.statement, &bytes, profile));
        // Relabelled, it is no receipt under any entry point.
        bytes[8 + 64] = profile as u8;
        assert!(!vk.verify_co_spliff(&w.statement, &bytes));
        assert!(!vk.verify(&w.statement, &bytes));
        assert!(!vk.verify_with_profile(&w.statement, &bytes, profile));
        bytes[8 + 64] = 5;
    }
    let mut other = w.statement.clone();
    other[0] ^= 1;
    assert!(!vk.verify_co_spliff(&other, &bytes));
    assert!(prove_rep3(&vk, &other, share_hints(&w)?).is_err());
    for i in 0..25 {
        let j = i * (bytes.len() - 1) / 24;
        bytes[j] ^= 1 << (i % 8);
        assert!(
            !vk.verify_co_spliff(&w.statement, &bytes),
            "tamper {i} offset {j}"
        );
        bytes[j] ^= 1 << (i % 8);
    }
    assert!(vk.verify_co_spliff(&w.statement, &bytes));
    let n = w.srel.tables[0].num_wires as usize;
    let r = receipt.row_rounds;
    let rank = p.profile.rank();
    let data = n.div_ceil(64);
    let bank = bank_width(p.profile, r, false);
    assert_eq!(bank, MASK_RINGS + r + 1 + direct::FREE_RINGS);
    let (t, a) = (receipt.traffic, receipt.attempts);
    // The rates of the three gates are checked over many receipts in
    // `response::rep3_gates_reject_at_their_expected_rates`.
    assert!(a.masks >= a.local && a.local >= a.data && a.data >= a.opened && a.opened >= 1);
    assert!(a.accepts.iter().all(|n| (a.data..=a.local).contains(n)));
    assert_eq!(t.gates, ChannelStats::default());
    // Key exchange, two resharing exchanges for the witness daBits, and
    // two per attempt for the replicated data mask.
    assert_eq!(t.setup.rounds, 3 + 2 * a.masks);
    assert_eq!(
        t.setup.bytes_per_party,
        32 + 16 * n + a.masks * 16 * data * 64 * direct::DATA_BITS
    );
    assert_eq!(t.conversion.rounds, 1);
    assert_eq!(t.conversion.bytes_per_party, n.div_ceil(8));
    // Root image, r rounds, final pair, witness ties; then per attempt the
    // mask image with its ties, three local bits, the data predicate and
    // the response.
    assert_eq!(
        t.proof.rounds,
        r + 3 + a.masks + a.local + a.predicate.rounds + a.opened
    );
    let broadcast = (rank + TIES) * 512
        + 192 * r
        + 128
        + a.masks * (rank + TIES) * 512
        + a.local
        + a.opened * (data + bank) * 512;
    assert_eq!(
        t.proof.bytes_per_party,
        broadcast + a.predicate.bytes_per_party
    );
    assert_eq!(t.proof.broadcast_bytes_per_party, broadcast);
    assert!(a.predicate.rounds >= 2 * a.data);
    // Header, roots, rounds, ties, digest, lift and hint flags, then at
    // most 31 bits and the unary quotient the norm bound leaves.
    let coordinates = (data + bank) * 64;
    let fixed = 8 + 64 + 2 + 2 + 48 + 336 * rank + 2 + 120 * (r + 1) + 2 + 480 * TIES + 32 + 4;
    let hint = 32 + 8 * rank + 2;
    let unary = 2 * ((coordinates * 2 * (coordinates + rank * 64)) as f64).sqrt() as usize;
    assert!(bytes.len() >= fixed + hint + coordinates * 31 / 8);
    assert!(bytes.len() <= fixed + hint + 2 * rank * 64 + (coordinates * 31 + unary).div_ceil(8));
    assert!(bytes.len() < CO_SPLIFF_SIZE_LIMIT);
    Ok(())
}

// `prove_rep3` checks its own receipt and refuses a statement that its
// shares do not satisfy, so no REP3 receipt with a mismatched public wire
// exists. The public ties of that relation are the verifier's and do not
// depend on who proved: check them with receipts that reach the verifier.
#[test]
fn verifier_ties_public_wires_of_the_rep3_relation() -> Result<()> {
    let w = crate::contract("spl", 1)?;
    let streams = w.streams();
    let public = crate::reprove::public_bits(&w.srel, &streams);
    crate::reprove::assert_public_ties_bind(&w.srel, &w.statement, &streams, &[0, public - 1]);
    Ok(())
}

#[test]
fn rep3_schedule_reuses_scratch_and_checks_all_skip_add_inputs() -> Result<()> {
    let mut t = crate::table("adder", 7);
    t.num_wires = 17;
    t.forward_schedule.extend([
        SkipAdd {
            dst_lo: 9,
            dst_hi: 10,
            inputs: [2, 3, 4, 5, 6, 7, 8],
        },
        SkipAdd {
            dst_lo: 11,
            dst_hi: 12,
            inputs: [2, 2, 3, 3, 4, 4, 8],
        },
        Maj3 {
            dst: 13,
            a: 2,
            b: 3,
            c: 4,
        },
        And {
            dst: 14,
            a: 8,
            b: 4,
        },
        Xor {
            dst: 15,
            a: 14,
            b: 12,
        },
        Not { dst: 16, a: 15 },
        Xor {
            dst: 14,
            a: 16,
            b: 14,
        },
    ]);
    // SkipAdd discards bit zero of the seven-input sum. Its remainder
    // must be a bit. Doubling the three inputs gives an exact full adder.
    let mut remainder: Vec<_> = (2..=8).map(|i| (i, 1)).collect();
    remainder.extend([(9, -2), (10, -4)]);
    t.constraints
        .push(spliff_core::srel::SparseRow::affine_bit(remainder));
    crate::linear(&mut t, [(2, 1), (3, 1), (4, 1), (11, -1), (12, -2)]);
    crate::linear(&mut t, [(12, 1), (13, -1)]);
    crate::linear(&mut t, [(14, 1), (12, 1), (1, -1)]);
    crate::linear(&mut t, [(15, 1), (16, 1), (1, -1)]);
    let count = crate::Builder::new(&mut t).popcount(&[2, 3, 4, 5, 6, 7, 8]);
    let width = t.num_wires as usize;
    let mut w = Witness::new("adder", &[]);
    w.table(t, 129, |i, r| r.put((i % 128) as u64, 7));
    let mut traffic = Traffic::default();
    let binary = trace::evaluate(
        &w.srel.tables[0],
        &w.statement,
        share_hints(&w)?,
        &mut traffic,
    )?;
    assert_eq!(traffic.gates.rounds, 2);
    assert_eq!(
        traffic.gates.bytes_per_party,
        (129usize * 9).div_ceil(8) + (129usize * 2).div_ceil(8)
    );
    let arithmetic = trace::convert(binary, 129 * width, &mut traffic)?;
    for p in 0..3 {
        assert_eq!(arithmetic[p].x[1], arithmetic[(p + 1) % 3].x[0]);
    }
    for i in 0..129 {
        let row = crate::tests::check_row(&w, 0, i);
        let sum = count
            .clone()
            .rev()
            .fold(0, |v, j| 2 * v + u32::from(row[j as usize]));
        assert_eq!(sum, (i % 128).count_ones());
        for (j, v) in row.into_iter().enumerate() {
            assert_eq!(
                arithmetic
                    .iter()
                    .map(|p| p.x[0][width * i as usize + j] as u64)
                    .fold(0, add60),
                u64::from(v)
            );
        }
    }
    let vk = VerifierKey::from_srel(w.srel.clone());
    let receipt = prove_rep3(&vk, &w.statement, share_hints(&w)?)?;
    assert_eq!(traffic.gates, receipt.traffic.gates);
    assert_eq!(receipt.traffic.setup.rounds, 3 + 2 * receipt.attempts.masks);
    assert!(vk.verify_co_spliff(&w.statement, &receipt.proof));
    assert!(!vk.verify(&w.statement, &receipt.proof));
    let mut tampered = receipt.proof;
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    assert!(!vk.verify_co_spliff(&w.statement, &tampered));
    Ok(())
}

#[test]
fn rep3_product_accepts_only_satisfying_private_input() -> Result<()> {
    let vk = VerifierKey::from_srel(crate::recursion::child_relation());
    // A non-byte-aligned single-byte public input, with a context tag in its high bits.
    let bits = |w: u8| {
        let s = [0, 1, w ^ 1];
        array::from_fn(|i| HintShare::new(1, [vec![s[i]], vec![s[(i + 1) % 3]]]))
    };
    let valid = prove_rep3(&vk, &[0x45], bits(1))?;
    assert!(vk.verify_co_spliff(&[0x45], &valid.proof));
    assert!(prove_rep3(&vk, &[0x45], bits(0)).is_err());
    assert!(prove_rep3(&vk, &[0x44], bits(1)).is_err());
    Ok(())
}

#[test]
fn rep3_matches_complete_hash_schedules() -> Result<()> {
    for w in [
        hashes::batch(hashes::Hash::Sha256, 1, false)?,
        hashes::batch(hashes::Hash::Blake3, 1, false)?,
        simon128()?,
    ] {
        let t = &w.srel.tables[0];
        let (shares, traffic) = trace_rep3(t, &w.statement, share_hints(&w)?)?;
        assert!(traffic.gates.rounds > 1);
        for (j, v) in crate::tests::check_row(&w, 0, 0).into_iter().enumerate() {
            let byte = shares.iter().fold(0, |acc, s| acc ^ s[0][j / 8]);
            assert_eq!((byte >> (j % 8)) & 1, u8::from(v), "{} wire {j}", t.name);
        }
        let vk = VerifierKey::from_srel(w.srel.clone());
        let result = prove_rep3(&vk, &w.statement, share_hints(&w)?);
        if t.num_wires as usize > spliff_verify::hop::SINGLE {
            assert!(result.is_err());
        } else {
            let mut proof = result?.proof;
            assert!(vk.verify_co_spliff(&w.statement, &proof));
            proof[0] ^= 1;
            assert!(!vk.verify_co_spliff(&w.statement, &proof));
        }
    }
    Ok(())
}

#[test]
fn rep3_gram_fold_1024_zero_beaver_exact_equality() -> Result<()> {
    for (n, k) in [(129usize, 128), (17, 1024)] {
        let mut bits = vec![0; n * k];
        blake3::Hasher::new()
            .update(b"rep3-test")
            .finalize_xof()
            .fill(&mut bits);
        for x in &mut bits {
            *x &= 1;
        }
        let f = prove_rep3_gram_fold(n, k, share_matrix(&bits)?)?;
        // One commitment broadcast and one difference broadcast, whatever k is.
        assert_eq!(f.traffic.online().rounds, 2);
        assert_eq!(f.traffic.online().bytes_per_party, 32 + 4 * gram::CHECKS);
        let pitch = n.div_ceil(64);
        let mut packed = vec![0u64; k * pitch];
        for (dst, col) in packed.chunks_exact_mut(pitch).zip(bits.chunks_exact(n)) {
            for (word, rows) in dst.iter_mut().zip(col.chunks(64)) {
                *word = rows.iter().fold(0u64, |a, &x| (a << 1) | u64::from(x));
            }
        }
        // Test oracle only: no party ever adds the three Gram shares.
        let [a, b, c] = &f.gram_shares;
        let mut values = a
            .iter()
            .zip(b)
            .zip(c)
            .map(|((a, b), c)| a.wrapping_add(*b).wrapping_add(*c));
        for (i, x) in packed.chunks_exact(pitch).enumerate() {
            for y in packed[i * pitch..].chunks_exact(pitch) {
                let dot = x.iter().zip(y).map(|(a, b)| (a & b).count_ones()).sum();
                assert_eq!(values.next(), Some(dot));
            }
        }
        assert!(values.next().is_none());
        for i in 0..3 {
            assert_eq!(f.shares[i][1], f.shares[(i + 1) % 3][0]);
        }
        for i in 0..n {
            for j in 0..18 {
                let wanted: i32 = (0..k)
                    .map(|a| i32::from(bits[a * n + i]) * i32::from(f.alpha[a][j]))
                    .sum();
                let z = f
                    .shares
                    .iter()
                    .fold(0u32, |s, p| s.wrapping_add(p[0][i][j]));
                assert_eq!(z as i32, wanted);
            }
        }
    }
    Ok(())
}
