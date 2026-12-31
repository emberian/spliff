use super::*;
use alloc::vec::Vec;

// Independent convolution in each slot, reducing every product.
fn schoolbook(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    let mut out = [0; PM60_D];
    for (x, y) in a.iter().zip(b) {
        for (s, twist) in TWISTS.into_iter().enumerate() {
            let k = s * 8;
            for i in 0..8 {
                for j in 0..8 {
                    let p = mul60(x[k + i], y[k + j]);
                    let t = &mut out[k + (i + j) % 8];
                    *t = add60(*t, if i + j < 8 { p } else { mul60(twist, p) });
                }
            }
        }
    }
    out
}

fn check(a: &[Ring60], b: &[Ring60]) {
    let expected = schoolbook(a, b);
    assert_eq!(inner_scalar(a, b), expected);
    assert_eq!(inner60(a, b), expected);
    let x: Vec<_> = a.iter().map(ntt16::forward).collect();
    let y: Vec<_> = b.iter().map(ntt16::forward).collect();
    assert_eq!(ntt16::dot(x.chunks(64).zip(y.chunks(64))), expected);
    if x.len() > ntt16::MAX_COLUMNS {
        assert_eq!(ntt16::dot(core::iter::once((&x[..], &y[..]))), expected);
        assert_eq!(ntt16::dot(x.chunks(97).zip(y.chunks(97))), expected);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    assert_eq!(neon::inner(a, b), expected);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: explicitly exercise both kernels on IFMA hosts.
    unsafe {
        if x86::avx2() {
            assert_eq!(x86::inner_avx2(a, b), expected);
        }
        if x86::ifma() {
            assert_eq!(x86::inner_ifma(a, b), expected);
        }
    }
}

fn check_transform(x: Ring60) {
    let mut y = x;
    transform_ring60(&mut y, false);
    for (i, twist) in TWISTS.into_iter().enumerate() {
        for j in 0..8 {
            let v = (0..8)
                .rev()
                .fold(0, |a, k| add60(mul60(a, twist), x[8 * k + j]));
            assert_eq!(y[8 * i + j], v);
        }
    }
    #[cfg(target_arch = "x86_64")]
    for (mut v, inverse) in [(x, false), (y, true)] {
        let mut reference = v;
        portable_stages(&mut reference, inverse);
        // SAFETY: each function is guarded by its corresponding test.
        unsafe {
            if x86::avx2() {
                let mut z = v;
                x86::transform_avx2(&mut z, inverse);
                assert_eq!(z, reference);
            }
            if x86::ifma() {
                x86::transform_ifma(&mut v, inverse);
                assert_eq!(v, reference);
            }
        }
    }
    transform_ring60(&mut y, true);
    assert_eq!(y, x);
}

#[test]
#[should_panic]
fn inner60_rejects_unpaired_rings() {
    inner60(&[[0; PM60_D]], &[]);
}

fn lazy_rings() -> impl Iterator<Item = Ring60> {
    let edges = [0, 1, P60 - 1, P60, P60 + 1, 2 * P60, 4 * P60, 8 * P60 - 1];
    let mut seed = 0xd1b5_4a32_d192_ed03u64;
    let random = (0..32).map(move |_| {
        core::array::from_fn(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % (8 * P60)
        })
    });
    [
        [0; PM60_D],
        [P60 - 1; PM60_D],
        [8 * P60 - 1; PM60_D],
        core::array::from_fn(|i| edges[i % edges.len()]),
    ]
    .into_iter()
    .chain(random)
}

#[test]
fn transform_ring60_matches_scalar() {
    for ring in lazy_rings() {
        // Only the inverse requires canonical inputs for its subtraction biases.
        let canonical = ring.map(|x| x % P60);
        for (mut got, inverse) in [(ring, false), (canonical, false), (canonical, true)] {
            let mut expected = got;
            scalar_stages(&mut expected, inverse);
            let expected = if inverse {
                expected.map(|x| canon60(div8_lazy(x)))
            } else {
                expected.map(reduce_lazy)
            };
            transform_ring60(&mut got, inverse);
            assert_eq!(got, expected, "inverse={inverse}");
        }
    }
}

#[test]
fn normalize_matches_scalar() {
    for ring in lazy_rings() {
        let mut got = ring;
        ntt16::normalize::<false, _>(&mut got);
        assert_eq!(got, ring.map(reduce_lazy));
        got = ring;
        ntt16::normalize::<true, _>(&mut got);
        assert_eq!(got, ring.map(|x| canon60(div8_lazy(x))));
    }
}

#[test]
fn normalize_at_lane_boundaries() {
    let mut values = [0, 1, P60 - 1, P60, P60 + 1, 2 * P60, 8 * P60, u64::MAX];
    let expected = values.map(|x| x % P60);
    ntt16::normalize::<false, _>(&mut values);
    assert_eq!(values, expected);

    for base in [0, P60 - 4, 4 * P60, 8 * P60 - 8] {
        let mut values: [u64; 8] = core::array::from_fn(|i| base + i as u64);
        let expected = values.map(|x| x % P60);
        ntt16::normalize::<true, _>(&mut values);
        assert!(values.iter().all(|&x| x < P60));
        assert_eq!(values.map(|x| (x * 8) % P60), expected);
    }
}

#[test]
fn slots_reduce_all_signed_digits() {
    let p = P60 as i64;
    let edges = [i64::MIN, -p - 1, -p, -1, 0, p, p + 1, i64::MAX];
    let x: [i64; PM60_D] = core::array::from_fn(|i| edges[i % edges.len()]);
    let mut y = slots60(&x);
    transform_ring60(&mut y, true);
    assert_eq!(y, x.map(|v| v.rem_euclid(p) as u64));
}

#[test]
fn inner60_and_transforms_1000() {
    let mut rng = blake3::Hasher::new_keyed(&[17; 32]).finalize_xof();
    let mut ring = || {
        let mut bytes = [0; PM60_D * 8];
        rng.fill(&mut bytes);
        core::array::from_fn(|i| u64::from_le_bytes(bytes.as_chunks::<8>().0[i]) % P60)
    };
    check(&[], &[]);
    for i in 0..1000 {
        let n = 1 + i % 97;
        let a: Vec<_> = (0..n).map(|_| ring()).collect();
        let b: Vec<_> = (0..n).map(|_| ring()).collect();
        check(&a, &b);
        let x = ring();
        check_transform(x);
    }
    let max = [P60 - 1; PM60_D];
    check_transform(max);
    for n in [1, 31, 32, 33, 64, 96, 255, 256, 257, 384, 512, 513] {
        let v = alloc::vec![max; n];
        check(&v, &v);
    }
    // Constant polynomials make every pointwise product (P-1)^2.
    let constant = core::array::from_fn(|j| if j % 8 == 0 { P60 - 1 } else { 0 });
    let v = alloc::vec![constant; 513];
    check(&v, &v);
}

#[test]
fn relative_norm_inverses() {
    let mut tr = crate::Transcript::cascade();
    assert_eq!(E4::ZERO.inv(), None);
    for twist in TWISTS {
        assert_eq!(Slot8::ZERO.inv_twisted(twist), None);
        for _ in 0..32 {
            let a = tr.draw_slot8(b"inverse");
            let b = a.inv_twisted(twist).unwrap();
            assert_eq!(a.mul_twisted(b, twist), Slot8::ONE);
            let e = tr.draw_e4(b"inverse");
            assert_eq!(e.mul(e.inv().unwrap()), E4::ONE);
        }
    }
}

#[test]
fn e4_matches_schoolbook() {
    let check = |a: E4, b: E4| {
        let mut expected = E4::ZERO;
        for i in 0..4 {
            for j in 0..4 {
                let p = mul60(a.0[i], b.0[j]);
                let t = &mut expected.0[(i + j) % 4];
                *t = add60(*t, if i + j < 4 { p } else { mul60(p, ZETA16) });
            }
        }
        assert_eq!(a.mul(b), expected);
    };
    // Maximize every Karatsuba leaf, then isolate all twisted monomials.
    let max = E4([P60 - 1; 4]);
    check(max, max);
    check(max, E4::ZERO);
    let basis = |i| E4(core::array::from_fn(|j| u64::from(i == j)));
    for i in 0..4 {
        for j in 0..4 {
            check(basis(i), basis(j));
        }
    }
    let mut tr = crate::Transcript::cascade();
    for _ in 0..1000 {
        let (a, b) = E4::unpack_pair(tr.draw_slot8(b"e4"));
        check(a, b);
    }
}
