use super::*;
use crate::{hashes, zkml_and_contracts};
use spliff_core::wire::TIES;
use spliff_core::{BitSliceOp::*, SpliffProof, TerminalProfile};
use spliff_verify::{
    sumcheck::{bank_width, MASK_RINGS},
    VerifierKey,
};

#[test]
fn rep3_produces_valid_standard_splf60_receipt_and_rejects_25_tampers() -> Result<()> {
    // REP3 opens a direct row. Use the public transfer with private
    // carries so this test is independent of the shielded note format.
    let w = crate::contract("spl", 1)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let receipt = prove_rep3(&vk, &w.statement, share_hints(&w)?)?;
    let mut bytes = receipt.proof;
    let p = SpliffProof::from_bytes(&bytes).unwrap();
    assert_eq!(p.columns, 1);
    assert_eq!(p.profile, TerminalProfile::StatisticalLhlZk72);
    assert_eq!(p.to_bytes(), bytes);
    assert!(vk.verify(&w.statement, &bytes));
    let mut other = w.statement.clone();
    other[0] ^= 1;
    assert!(!vk.verify(&other, &bytes));
    assert!(prove_rep3(&vk, &other, share_hints(&w)?).is_err());
    for i in 0..25 {
        let j = i * (bytes.len() - 1) / 24;
        bytes[j] ^= 1 << (i % 8);
        assert!(!vk.verify(&w.statement, &bytes), "tamper {i} offset {j}");
        bytes[j] ^= 1 << (i % 8);
    }
    let n = w.srel.tables[0].num_wires as usize;
    let r = receipt.row_rounds;
    let width = n.div_ceil(64) + bank_width(p.profile, r, false);
    let t = receipt.traffic;
    assert_eq!(t.gates, ChannelStats::default());
    assert_eq!(t.setup.rounds, 3);
    assert_eq!(t.setup.bytes_per_party, 32 + 16 * n);
    assert_eq!(t.conversion.rounds, 1);
    assert_eq!(t.conversion.bytes_per_party, n.div_ceil(8));
    assert_eq!(t.proof.rounds, r + 4);
    assert_eq!(
        t.proof.bytes_per_party,
        (2 * p.profile.rank() + 2 * TIES + width) * 512 + 192 * r + 128
    );
    assert_eq!(t.proof.wan_bytes_per_party(), 2 * t.proof.bytes_per_party);
    let w = zkml_and_contracts::attention_with_query(64, 0xaafe)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let q = prove_rep3(&vk, &w.statement, share_hints(&w)?)?;
    assert!(vk.verify(&w.statement, &q.proof));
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
            inputs: [2, 2, 3, 3, 4, 4, 0],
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
        (129usize * 6).div_ceil(8) + 129usize.div_ceil(8)
    );
    let arithmetic = trace::convert(binary, 129 * 17, &mut traffic);
    for p in 0..3 {
        assert_eq!(arithmetic[p].x[1], arithmetic[(p + 1) % 3].x[0]);
    }
    for i in 0..129 {
        let row = crate::tests::check_row(&w, 0, i);
        for (j, v) in row.into_iter().enumerate() {
            assert_eq!(
                arithmetic
                    .iter()
                    .map(|p| p.x[0][17 * i as usize + j] as u64)
                    .fold(0, add60),
                u64::from(v)
            );
        }
    }
    let vk = VerifierKey::from_srel(w.srel.clone());
    let receipt = prove_rep3(&vk, &w.statement, share_hints(&w)?)?;
    assert_eq!(traffic.gates, receipt.traffic.gates);
    assert!(vk.verify(&w.statement, &receipt.proof));
    Ok(())
}

#[test]
fn rep3_product_accepts_only_satisfying_private_input() -> Result<()> {
    let vk = VerifierKey::from_srel(crate::recursion::child_relation());
    // A non-byte-aligned public input, with a context tag in its high bits.
    let bits = |w: u8| {
        let s = [0, 1, w ^ 1];
        array::from_fn(|i| HintShare::new(1, [vec![s[i]], vec![s[(i + 1) % 3]]]))
    };
    let valid = prove_rep3(&vk, &[0x45], bits(1))?;
    assert!(vk.verify(&[0x45], &valid.proof));
    assert!(prove_rep3(&vk, &[0x45], bits(0)).is_err());
    assert!(prove_rep3(&vk, &[0x44], bits(1)).is_err());
    Ok(())
}

#[test]
fn rep3_matches_complete_hash_schedules() -> Result<()> {
    for hash in [hashes::Hash::Sha256, hashes::Hash::Blake3] {
        let w = hashes::batch(hash, 1, false)?;
        let t = &w.srel.tables[0];
        let (shares, traffic) = trace_rep3(t, &w.statement, share_hints(&w)?)?;
        assert!(traffic.gates.rounds > 1);
        for (j, v) in crate::tests::check_row(&w, 0, 0).into_iter().enumerate() {
            let byte = shares.iter().fold(0, |acc, s| acc ^ s[0][j / 8]);
            assert_eq!((byte >> (j % 8)) & 1, u8::from(v), "{hash:?} wire {j}");
        }
        let vk = VerifierKey::from_srel(w.srel.clone());
        assert!(prove_rep3(&vk, &w.statement, share_hints(&w)?).is_err());
    }
    Ok(())
}

#[test]
fn rep3_gram_fold_1024_zero_beaver_exact_equality() -> Result<()> {
    let n = 17;
    for k in [128, 1024] {
        let mut bits = vec![0; n * k];
        blake3::Hasher::new()
            .update(b"rep3-test")
            .finalize_xof()
            .fill(&mut bits);
        for x in &mut bits {
            *x &= 1;
        }
        let f = prove_rep3_gram_fold(n, k, share_matrix(&bits)?)?;
        assert_eq!(f.traffic.online().rounds, 1);
        assert_eq!(f.traffic.online().bytes_per_party, 4 * k * (k + 1) / 2);
        let packed: Vec<_> = bits
            .chunks_exact(n)
            .map(|v| v.iter().fold(0u32, |a, &x| (a << 1) | u32::from(x)))
            .collect();
        let mut values = f.gram.iter();
        for i in 0..k {
            for j in i..k {
                assert_eq!(
                    values.next().copied(),
                    Some((packed[i] & packed[j]).count_ones() as i32)
                );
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

#[test]
fn rep3_salt_capacity_and_deterministic_response_bounds() {
    let profile = TerminalProfile::StatisticalLhlZk72;
    let rank = profile.rank();
    // Conditional source budget only. One independently sampled honest
    // salt summand suffices for this count, excluding all dedicated pads.
    for support in 1u8..=255 {
        let s = support.count_ones() as usize;
        let input = (8 * s * (profile.secret_rings() + rank) - MASK_RINGS) * 18;
        let capacity = 8 * s * 60 * (rank + TIES);
        assert!(input >= capacity + 256 + 8);
        assert!(input - capacity - 264 >= 384);
    }
    // Units of 2^17. Root error <= 1 and carry rounding <= 1024.
    let sigma = 1usize << (profile.rice(1) - 17);
    let worst = 3 * (1 + 128);
    assert!(2 * worst < 2 * sigma); // Rice quotient <= 1
    assert!((128 + worst) * (1 << 17) < 2 * (sigma << 17) - 399);
    // Each pair c_j + i c_{j+32} has modulus <= sqrt(8) at
    // every odd root. Triangle + Parseval give operator norm < 91.
    const { assert!((PM60_D / 2).pow(2) * 8 < 91 * 91) };
    let min_width = 1 + bank_width(profile, 2, false);
    for width in min_width..=384 {
        let z = width * (3usize * 91 + 3).pow(2);
        let carry = rank * (2 * sigma + 4 * 91 + 3).pow(2);
        assert!(z + carry < 2 * (width + rank) * sigma * sigma);
    }
}
