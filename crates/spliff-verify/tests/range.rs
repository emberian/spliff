//! The range check against a direct reference prover that materializes
//! every level of the fraction tree.
use spliff_core::{field::signed60, Slot8, Transcript, E4};
use spliff_verify::{
    pcs::{e4_sc_next, E4Cursor},
    range::{interpolate, join, mix, Claim, Fraction, Shape},
    tensor_bin1::eq_e4,
};

fn int(v: i64) -> E4 {
    E4::from_scalar(signed60(v.into()))
}

fn pack(mut v: Vec<E4>) -> Vec<(Slot8, Slot8)> {
    while v.len() % 4 != 0 {
        v.push(E4::ZERO);
    }
    v.chunks_exact(4)
        .map(|c| (E4::pack_pair(c[0], c[1]), E4::pack_pair(c[2], c[3])))
        .collect()
}

/// Balanced digits of every multiplicity, written into the planes of `w`.
fn write_counts(shape: &Shape, w: &mut [i64]) {
    let size = 1usize << shape.bits;
    let half = size as i64 / 2;
    let start = shape.hist * 64;
    let mut counts = vec![0i64; size];
    for i in 0..1usize << shape.log {
        if (start..start + size).contains(&i) {
            continue;
        }
        let covered = !(start..start + shape.planes * size).contains(&i);
        let digit = if covered { w.get(i).copied().unwrap_or(0) } else { 0 };
        if let Some(c) = counts.get_mut((digit + half) as usize) {
            *c += 1;
        }
    }
    let offset = (0..shape.planes).fold(0, |x, p| x + (half << (shape.bits * p)));
    for (t, &c) in counts.iter().enumerate() {
        for p in 0..shape.planes {
            w[start + p * size + t] = ((c + offset) >> (shape.bits * p)) % size as i64 - half;
        }
    }
}

fn leaves(shape: &Shape, w: &[i64], pole: E4) -> Vec<Fraction> {
    let size = 1usize << shape.bits;
    let start = shape.hist * 64;
    (0..1usize << shape.log)
        .map(|i| {
            if (start..start + size).contains(&i) {
                let t = i - start;
                let count = (0..shape.planes).fold(E4::ZERO, |x, p| {
                    x.add(int(w[start + p * size + t]).scale(1 << (shape.bits * p)))
                });
                [E4::ZERO.sub(count), pole.add(int(t as i64 - size as i64 / 2))]
            } else if (start..start + shape.planes * size).contains(&i) {
                [E4::ONE, pole]
            } else {
                [E4::ONE, pole.add(int(w.get(i).copied().unwrap_or(0)))]
            }
        })
        .collect()
}

/// Returns the messages and the claim, or `None` where an honest prover
/// would find its own round inconsistent.
fn prove(shape: &Shape, w: &[i64], tr: &mut Transcript) -> (Vec<E4>, Option<Claim>) {
    let pole = tr.draw_e4(b"range/pole");
    let mut levels = vec![leaves(shape, w, pole)];
    while levels.last().unwrap().len() > 1 {
        let next = levels.last().unwrap().chunks(2).map(|c| join(c[0], c[1])).collect();
        levels.push(next);
    }
    levels.reverse();
    let mut out = Vec::new();
    let mut consistent = levels[0][0][0] == E4::ZERO;
    let mut point: Vec<E4> = Vec::new();
    let mut v = [E4::ZERO; 2];
    for depth in 0..shape.log {
        let m = if depth == 0 { E4::ZERO } else { tr.draw_e4(b"range/mix") };
        let mut claim = mix(v, m);
        let mut pairs: Vec<[Fraction; 2]> =
            levels[depth + 1].chunks(2).map(|c| [c[0], c[1]]).collect();
        let term = |[l, r]: [Fraction; 2]| mix(join(l, r), m);
        let mut next = vec![E4::ZERO];
        for k in 0..depth {
            let rest = eq_e4(&point[k + 1..]);
            let at = |x: E4| {
                pairs.chunks(2).zip(&rest).fold(E4::ZERO, |sum, (ab, &e)| {
                    let mid = core::array::from_fn(|s| interpolate(ab[0][s], ab[1][s], x));
                    sum.add(e.mul(term(mid)))
                })
            };
            let (zero, one, two) = (at(E4::ZERO), at(E4::ONE), at(E4::from_scalar(2)));
            let p = point[k];
            consistent &= E4::ONE.sub(p).mul(zero).add(p.mul(one)) == claim;
            for y in [zero, two] {
                out.push(y);
                tr.absorb_e4(&y);
            }
            // Follow the verifier's derived value so a false claim stays false.
            let one = claim.sub(E4::ONE.sub(p).mul(zero)).mul(p.inv().unwrap());
            let x = tr.draw_e4(b"range/sc");
            claim = e4_sc_next(zero.add(one), zero, two, x);
            pairs = pairs
                .chunks(2)
                .map(|ab| core::array::from_fn(|s| interpolate(ab[0][s], ab[1][s], x)))
                .collect();
            next.push(x);
        }
        let [left, right] = pairs[0];
        consistent &= term([left, right]) == claim;
        for y in left.into_iter().chain(right) {
            out.push(y);
            tr.absorb_e4(&y);
        }
        next[0] = tr.draw_e4(b"range/child");
        v = interpolate(left, right, next[0]);
        point = next;
    }
    let claim = shape.finish(tr, point, v, pole);
    (out, consistent.then_some(claim))
}

/// Evaluate the claim's weight at every Boolean point and take the inner
/// product with the vector.
fn inner(shape: &Shape, claim: &Claim, w: &[i64]) -> E4 {
    (0..1usize << shape.log).fold(E4::ZERO, |sum, i| {
        let x: Vec<E4> = (0..shape.log).map(|b| E4::from_scalar((i >> b & 1) as u64)).collect();
        sum.add(claim.eval(shape, &x).mul(int(w.get(i).copied().unwrap_or(0))))
    })
}

fn vector(shape: &Shape, rings: usize, seed: u8) -> Vec<i64> {
    let mut tr = Transcript::new(&[seed; 32], &[7; 32]);
    let size = 1i64 << shape.bits;
    let mut w: Vec<i64> = (0..rings * 64)
        .map(|_| (tr.draw_u64_p60(b"digit") % size as u64) as i64 - size / 2)
        .collect();
    // Many equal digits force a multiplicity beyond one plane.
    for x in w.iter_mut().take(rings * 16) {
        *x = -size / 2;
    }
    write_counts(shape, &mut w);
    w
}

fn shapes() -> Vec<(Shape, usize)> {
    [(6, 3, 8, 13), (6, 2, 0, 16), (8, 2, 4, 12), (12, 2, 64, 200)]
        .into_iter()
        .map(|(bits, planes, hist, rings)| (Shape::new(bits, planes, hist, rings).unwrap(), rings))
        .collect()
}

#[test]
fn honest_vectors_verify_and_reduce_to_the_stated_linear_claim() {
    for (shape, rings) in shapes() {
        let w = vector(&shape, rings, 1);
        let mut tr = Transcript::new(&[3; 32], &[5; 32]);
        let (messages, claim) = prove(&shape, &w, &mut tr.clone());
        let claim = claim.expect("honest prover");
        let packed = pack(messages);
        let mut cursor = E4Cursor::new(&packed);
        let got = shape.verify(&mut tr, &mut cursor).expect("verifier");
        assert_eq!(got.point, claim.point);
        assert_eq!(got.target, claim.target);
        assert_eq!(inner(&shape, &got, &w), got.target, "{shape:?}");
    }
}

#[test]
fn digits_outside_the_table_are_rejected_for_any_multiplicities() {
    for (shape, rings) in shapes() {
        let size = 1i64 << shape.bits;
        for bad in [size / 2, -size / 2 - 1, 3 * size, (1 << 44) + 5] {
            let mut w = vector(&shape, rings, 2);
            let covered = if shape.hist == 0 { shape.hist_rings() * 64 + 9 } else { 9 };
            w[covered] = bad;
            for recount in [false, true] {
                if recount {
                    write_counts(&shape, &mut w);
                }
                let mut tr = Transcript::new(&[3; 32], &[5; 32]);
                let (messages, claim) = prove(&shape, &w, &mut tr.clone());
                assert!(claim.is_none());
                let packed = pack(messages);
                assert!(shape.verify(&mut tr, &mut E4Cursor::new(&packed)).is_none());
            }
        }
    }
}

#[test]
fn a_wrong_multiplicity_or_any_changed_message_is_rejected() {
    let (shape, rings) = shapes().remove(2);
    let mut w = vector(&shape, rings, 4);
    let tr = Transcript::new(&[3; 32], &[5; 32]);
    let (messages, _) = prove(&shape, &w, &mut tr.clone());
    for i in 0..messages.len() {
        let mut changed = messages.clone();
        changed[i] = changed[i].add(E4::ONE);
        let packed = pack(changed);
        let got = shape.verify(&mut tr.clone(), &mut E4Cursor::new(&packed));
        // The last level's four values are checked by the linear claim.
        assert!(got.is_none_or(|c| inner(&shape, &c, &w) != c.target), "message {i}");
    }
    w[shape.hist * 64 + 3] += 1;
    let (messages, claim) = prove(&shape, &w, &mut tr.clone());
    assert!(claim.is_none());
    let packed = pack(messages);
    assert!(shape.verify(&mut tr.clone(), &mut E4Cursor::new(&packed)).is_none());
}

#[test]
fn shapes_reject_misaligned_or_short_multiplicity_segments() {
    assert!(Shape::new(12, 2, 64, 200).is_some());
    assert!(Shape::new(12, 2, 32, 200).is_none());
    assert!(Shape::new(12, 2, 128, 200).is_none());
    assert!(Shape::new(12, 1, 64, 200).is_none());
    assert!(Shape::new(5, 4, 0, 16).is_none());
    assert_eq!(Shape::planes_for(12, 22), 2);
    assert_eq!(Shape::planes_for(12, 23), 3);
    assert_eq!(Shape::planes_for(15, 28), 2);
}
