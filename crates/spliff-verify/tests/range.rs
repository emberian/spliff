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
            match n {
                1 => 333,
                61 => 476,
                _ => 622,
            },
            "data rings {n}"
        );
    }
    assert!(Shape::new(0, true).is_none());
    assert!(Shape::new(MAX_RINGS / PLANES, true).is_none());
}

#[test]
fn recursive_segments_are_disjoint_and_shrink() {
    use spliff_verify::hiding::masks::PadCodec;
    use spliff_verify::pcs::{
        layers::{Layer, COLUMN, MASK_CAP, MAX_BLOCKS, MAX_WIDTH, TREE_BLIND},
        PCS_GAMMA, PCS_Z_RINGS,
    };

    assert_eq!(MAX_BLOCKS, 65_536);
    // Layout changes only at block and power-of-two boundaries.
    let inputs = (24..=1024)
        .map(|i| i * 1024)
        .chain((20..=29).map(|i| 1 << i));
    for boundary in inputs {
        for size in [boundary - PLANES, boundary, boundary + PLANES] {
            if size > MAX_RINGS {
                continue;
            }
            let mut shape = Shape {
                data: size / PLANES,
                size,
                narrow: true,
            };
            while !shape.leaf() {
                let lay = Layer::new(shape).expect("every non-leaf must reduce");
                assert!(lay.next.size < shape.size);
                assert_eq!(lay.r_blk, lay.w.len);
                assert_eq!(lay.m, shape.size.div_ceil(lay.r_blk));
                assert!(lay.m <= lay.mp && lay.mp <= MAX_BLOCKS);
                assert!(lay.t[0].1 >= PCS_GAMMA * lay.mp);
                assert!(lay.z[0].1 >= PCS_Z_RINGS * lay.mp);
                let top = lay.t.last().unwrap().0;
                assert!(top.len <= MAX_WIDTH && lay.z.last().unwrap().1 <= MAX_WIDTH);
                assert_eq!(
                    lay.pads + PadCodec::WIDE.rings(shape.masks()) + TREE_BLIND,
                    top.offset + top.len
                );
                let mut segments = vec![lay.w, lay.low[0], lay.low[1]];
                segments.extend(lay.t.iter().chain(&lay.z).map(|level| level.0));
                segments.sort_by_key(|s| s.offset);
                let mut end = 0;
                for seg in segments {
                    assert!(end <= seg.offset);
                    assert_eq!(seg.offset % seg.align, 0);
                    end = seg.offset + seg.len;
                }
                assert_eq!(end, lay.next.data);
                shape = lay.next;
            }
            let tail = spliff_verify::pcs::layers::logup::Layout::new(shape);
            assert!(tail.rings().div_ceil(COLUMN) <= 13);
            assert!(PadCodec::WIDE.rings(shape.masks()) <= MASK_CAP);
        }
    }
}
