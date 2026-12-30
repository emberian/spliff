//! Small reference checks for the radix-four opening.
use spliff_core::{field::signed60, E4};
use spliff_verify::{
    pcs::layers::{leaf_width, Shape, LEAF_LOW_RINGS, LEAF_MAX, MAX_RINGS, PLANES},
    range::{basis, eq_prefix, p2, p4},
    tensor_bin1::eq_e4,
};

fn int(v: i128) -> E4 {
    E4::from_scalar(signed60(v))
}

#[test]
fn vanishing_tables() {
    for a in -8..=8 {
        assert_eq!(p2(int(a)) == E4::ZERO, (0..=1).contains(&a));
        assert_eq!(p4(int(a)) == E4::ZERO, (-2..=1).contains(&a));
    }
    let mut nonzero = 0;
    for a in -2..=1 {
        for b in -2..=1 {
            let v = p4(int(2 * b - a));
            if v != E4::ZERO {
                assert!([int(24), int(120), int(360)].contains(&v));
                nonzero += 1;
            }
        }
    }
    assert_eq!(nonzero, 8);
}

#[test]
fn libra_masks_have_zero_boolean_sum() {
    for degree in [3, 5, 9] {
        for remain in 0..6 {
            let mut terms = basis(E4::ZERO, degree, remain).zip(basis(E4::ONE, degree, remain));
            assert_eq!(basis(E4::ZERO, degree, remain).count(), degree);
            assert!(terms.all(|(x, y)| x.add(y) == E4::ZERO));
        }
    }
}

#[test]
fn ragged_inner_product() {
    let a = [int(2), int(-3), int(5)];
    let b = [int(7), int(4), int(11)];
    for len in 0..=8 {
        let sum = eq_e4(&a)
            .into_iter()
            .zip(eq_e4(&b))
            .take(len)
            .fold(E4::ZERO, |s, (x, y)| s.add(x.mul(y)));
        assert_eq!(eq_prefix(&a, &b, len), sum);
    }
}

#[test]
fn one_column_through_layer_boundaries() {
    for n in [
        1,
        61,
        LEAF_MAX / PLANES - 32,
        LEAF_MAX / PLANES,
        32768,
        65536,
        100_000,
        MAX_RINGS / PLANES - 32,
    ] {
        assert_eq!(
            leaf_width(n).unwrap() + LEAF_LOW_RINGS,
            256,
            "data rings {n}"
        );
    }
    assert!(Shape::new(0, true).is_none());
    assert!(Shape::new(MAX_RINGS / PLANES, true).is_none());
}
