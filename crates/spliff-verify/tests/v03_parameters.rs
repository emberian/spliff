//! Rust counterparts of V03IntegerLayout, ReceiptBudget and FoldedPacking.
#![cfg(not(target_family = "wasm"))]

use spliff_core::{
    codec::{DROP_T, MAX_UNARY_Q},
    srel::{popcount_width, SparseRow},
    TerminalProfile::*,
    P60, PM60_D, PM60_RANK,
};
use spliff_prover::pcs::decomp_u60;
use spliff_verify::{
    folded, links::fold::TAU, pcs::layers, range, sumcheck, tensor_bin1, terminal,
    TERMINAL_DATA_RINGS,
};

#[test]
fn gram_digits_and_integer_rows() {
    assert_eq!(SparseRow::MAX_SHIFT, 45);
    assert_eq!(folded::G_DIGITS, 4);
    assert_eq!(folded::G_POWERS, [1, 1 << 15, 1 << 30, 1 << 45]);
    for entry in [0, 1, (1 << 45) - 1, 1 << 45, P60 / 2 - 1] {
        let sum = decomp_u60(entry).into_iter().zip(folded::G_POWERS).fold(
            i128::from(folded::G_OFFSET),
            |acc, (d, weight)| {
                assert!((-16384..16384).contains(&d));
                acc + i128::from(d) * i128::from(weight)
            },
        );
        assert_eq!(sum, i128::from(entry));
    }
    for n in 0..=32 {
        let width = match n {
            1..=15 => Some(4),
            16..=31 => Some(5),
            _ => None,
        };
        assert_eq!(popcount_width(n), width);
    }
    assert_eq!((TAU, tensor_bin1::R, folded::Y_COLUMN_RINGS), (18, 768, 16));
}

#[test]
fn one_column_terminal_budgets() {
    assert_eq!((DROP_T, MAX_UNARY_Q), (18, 24));
    assert_eq!(TERMINAL_DATA_RINGS, 1048);
    assert_eq!(TERMINAL_DATA_RINGS + terminal::BLIND - PM60_RANK, 1176);
    for (profile, rank, secret, rice, op, bank) in [
        (CompactZk, 22, 24, 24, 80, 36),
        (ZeroAbortZk, 24, 26, 25, 160, 38),
        (StatisticalLhlZk, 26, 78, 26, 160, 78),
        (StatisticalLhlZk72, 26, 78, 26, 160, 78),
        (CoSpliffZk, 26, 109, 30, 24, 121),
    ] {
        assert_eq!(profile.rank(), rank);
        assert_eq!(profile.secret_rings(), secret);
        assert_eq!(profile.rice(1), rice);
        if profile != CoSpliffZk {
            assert_eq!((profile.rice(3), profile.rice(5)), (26, 26));
        }
        assert_eq!(sumcheck::bank_width(profile, 0, false), bank);
        assert_eq!(sumcheck::bank_width(profile, 16, false), bank + 17);
        for amplitude in 0..=4 {
            let lift = [amplitude; PM60_D];
            assert_eq!(
                terminal::profile_operator_bound(profile, &lift),
                terminal::operator_bound(&lift, op)
            );
        }
    }
}

#[test]
fn folded_grids_and_leaf_capacity() {
    assert_eq!((range::degree(0, false), range::degree(1, false)), (9, 5));
    assert_eq!(layers::logup::CODEC.bits, 12);
    assert_eq!(layers::LEAF_WIDTH + layers::LEAF_LOW_RINGS, 622);
    assert_eq!(layers::BLIND_START, layers::COLUMN + layers::PARTIAL_RINGS);
    assert_eq!(layers::MASK_START + layers::MASK_CAP, layers::LEAF_WIDTH);
    let blind = layers::MASK_START - layers::BLIND_START;
    assert_eq!(
        (layers::BLIND_START, blind, layers::MASK_CAP),
        (536, 64, 10)
    );
    assert_eq!(layers::BLIND.div_ceil(blind), 6);
    assert_eq!(layers::TREE_BLIND, 51);
}
