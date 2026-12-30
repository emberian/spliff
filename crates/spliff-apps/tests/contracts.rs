//! Exercise the larger contract shapes through the serialized verifier.
use spliff_apps::{
    zkml_and_contracts::{
        shielded_transfers, shielded_transfers_with_paths, threshold_delegation, Note,
        ShieldedTransfer, Threshold,
    },
    Result, Witness,
};
use spliff_core::PrivacyMode;
use spliff_prover::try_prove_relation;
use spliff_verify::VerifierKey;

mod support;

// The receipt verifies through the serialized key. A receipt whose claim
// differs from the witness in the low bit of one public byte, with that
// claim's digest inside it, is rejected by the public tie of that wire.
fn round_trip(w: Witness, changed_byte: usize) {
    support::assert_public_ties_bind(&w.srel, &w.statement, &w.streams(), &[8 * changed_byte]);
}

#[test]
fn shielded_membership_receipt() -> Result<()> {
    let note = |value, seed| Note {
        value,
        blinding: [seed; 32],
    };
    let transfer = ShieldedTransfer {
        spent: note(1 << 63, 1),
        payment: note(1, 2),
        change: note((1 << 63) - 1, 3),
    };
    let path = std::array::from_fn::<_, 8, _>(|i| ([i as u8; 32], i % 3 == 0));
    let key = blake3::derive_key("spliff/note/parent/v2", &[]);
    let mut root = transfer.spent.commitment();
    for (sibling, right) in path {
        let mut pair = [root, sibling];
        if right {
            pair.swap(0, 1);
        }
        root = *blake3::keyed_hash(&key, pair.as_flattened()).as_bytes();
    }
    let w = shielded_transfers_with_paths(vec![(transfer, path)])?;
    assert_eq!(w.statement[..32], root);
    round_trip(w, 31);
    Ok(())
}

#[test]
fn threshold_delegation_receipt() -> Result<()> {
    let w = threshold_delegation(1, Threshold::new(16, 24)?)?;
    // Change a bit of the final worker response in the last hop.
    round_trip(w, 16 * (3 + 2 * 24) * 60 / 8 - 1);
    Ok(())
}

#[test]
fn shielded_prefix_truncation_forgery_rejected() -> Result<()> {
    let note = |value, seed| Note {
        value,
        blinding: [seed; 32],
    };
    let row0 = || ShieldedTransfer {
        spent: note(100, 1),
        payment: note(40, 2),
        change: note(60, 3),
    };
    let row1 = ShieldedTransfer {
        spent: note(1 << 63, 4),
        payment: note(1 << 62, 5),
        change: note(1 << 62, 6),
    };
    let w2 = shielded_transfers(vec![row0(), row1])?;
    let w1 = shielded_transfers(vec![row0()])?;
    assert_eq!(w1.srel.vk_digest(), w2.srel.vk_digest());
    let vk = VerifierKey::from_srel(w2.srel.clone());
    let engine = spliff_cpu::CpuEngine::new();

    // 1. Proving only row 0 against the 2-row statement MUST be rejected at layout/statement check.
    assert!(
        try_prove_relation(
            &engine,
            &w1.srel,
            &w2.statement,
            &w1.streams(),
            PrivacyMode::ZkConstantTime,
        )
        .is_err(),
        "proving 1 row against a 2-row shielded-transfer statement must fail"
    );

    // 2. A valid 1-row proof for row 0 MUST NOT verify against the 2-row statement,
    // and check_app_statement directly rejects active_rows=[1] on stmt2.
    let proof1 = try_prove_relation(
        &engine,
        &w1.srel,
        &w1.statement,
        &w1.streams(),
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    assert!(vk.verify(&w1.statement, &proof1));
    assert!(!vk.verify(&w2.statement, &proof1));
    assert!(
        spliff_verify::relation::check_app_statement(&w2.srel, &[1], 1024, &w2.statement)
            .is_none()
    );

    // 3. The assertion in 2 stops at the statement-digest compare. Give the
    // verifier a one-row receipt that carries the digest of the two-row
    // statement: only the trailer check is left to reject it.
    support::assert_dropped_rows_rejected(&w2.srel, &w2.statement, &w2.streams(), &[1]);
    Ok(())
}
