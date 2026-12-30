//! Exercise the larger contract shapes through the serialized verifier.
use spliff_apps::{
    zkml_and_contracts::{
        shielded_transfers_with_paths, threshold_delegation, Note, ShieldedTransfer, Threshold,
    },
    Result, Witness,
};
use spliff_core::{PrivacyMode, SrelBundle};
use spliff_prover::try_prove_relation;
use spliff_verify::VerifierKey;

fn round_trip(w: Witness, changed_byte: usize) {
    let proof = try_prove_relation(
        &spliff_cpu::CpuEngine::new(),
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
    let mut statement = w.statement;
    assert!(vk.verify(&statement, &proof));
    statement[changed_byte] ^= 1;
    assert!(!vk.verify(&statement, &proof));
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
