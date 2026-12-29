//! Two-sided, two-sample KS with exact conditional permutation tails.
//! A tie group advances the empirical CDFs simultaneously.
use crate::{field::*, gaussian, ntt::*, transcript::*};
use gaussian::{Masks, Width};
use num_bigint::BigUint;

fn ks(a: &[i64], b: &[i64]) -> (usize, BigUint, BigUint) {
    let n = a.len();
    assert_eq!(n, b.len());
    let mut groups = std::collections::BTreeMap::<i64, [usize; 2]>::new();
    for &x in a {
        groups.entry(x).or_default()[0] += 1;
    }
    for &x in b {
        groups.entry(x).or_default()[1] += 1;
    }
    let mut diff = 0isize;
    let mut d = 0;
    for [x, y] in groups.values() {
        diff += *x as isize - *y as isize;
        d = d.max(diff.unsigned_abs());
    }
    // Count labelings that stay strictly inside the observed boundary.
    let mut ways = vec![BigUint::default(); n + 1];
    ways[0] = 1u32.into();
    let mut k = 0usize;
    for [x, y] in groups.values() {
        for _ in 0..x + y {
            k += 1;
            for j in (1..=n.min(k)).rev() {
                let (prev, next) = ways.split_at_mut(j);
                next[0] += &prev[j - 1];
            }
        }
        for (j, w) in ways.iter_mut().enumerate() {
            if (2 * j).abs_diff(k) >= d {
                *w = BigUint::default();
            }
        }
    }
    let mut all = BigUint::from(1u32);
    for j in 1..=n {
        all = all * (n + j) / j;
    }
    (d, &all - &ways[n], all)
}

// Single-ring P61 control for the shared CDT and Q192 rejection sampler.
// One coordinate per independent acceptance. This diagnostic does not
// model the R36 folding transcript or its joint distribution.
fn draws(value: i64, w: Width) -> Vec<i64> {
    let key = Key::new("KS", D);
    let secret = vec![value; D];
    let c = key.commit(&secret);
    let mut rng = Masks::new();
    let mut sample = vec![];
    while sample.len() < 512 {
        let mut y = vec![0; D];
        rng.fill_discrete_gaussian(&mut y, w);
        let a = key.commit(&y);
        let mut tr = Tape::new(None, b"KS", b"");
        let mut copy = c.clone();
        tr.scalars(&mut copy).unwrap();
        let mut copy = a.clone();
        tr.scalars(&mut copy).unwrap();
        let q = Challenge::draw(&mut tr.coins("sparse"));
        let mut shift = vec![0; D];
        q.add(&secret, &mut shift);
        for (x, &v) in y.iter_mut().zip(&shift) {
            *x += v;
        }
        let mut ratio = gaussian::Ratio::new(LOG_M.0, LOG_M.1);
        ratio.add(&y, &shift, w);
        if rng.accept(ratio) {
            for (j, b) in key.commit(&y).into_iter().enumerate() {
                assert_eq!(b, red(a[j] + mul(c[j], q.freq[j % D])));
            }
            sample.push(y[0]);
        }
    }
    sample
}
// The width ratio alpha = 7 / 2 of the R36 terminal and its ln M = 12 / alpha + 1 / (2 alpha^2).
const WIDE: (u128, u128) = (7, 2);
const LOG_M: (u64, u64) = (170, 49);
#[test]
fn hiding_ks() {
    let w = Width::covering(
        (D as u128 * (48 * 8u128).pow(2) * WIDE.0 * WIDE.0).div_ceil(WIDE.1 * WIDE.1),
    );
    let a = draws(-8, w);
    let b = draws(7, w);
    let mut s = vec![0; 512];
    Masks::new().fill_discrete_gaussian(&mut s, w);
    for (label, x, y) in [
        ("extremes", &a, &b),
        ("negative vs simulator", &a, &s),
        ("positive vs simulator", &b, &s),
    ] {
        let (d, num, den) = ks(x, y);
        eprintln!(
            "KS {label} D={d}/512 exact p scaled by 10^6 = {}",
            (&num * 1_000_000u32) / &den
        );
        assert!(num * 10_000u32 >= den, "KS tail below 1/10000");
    }
}
#[test]
fn exact_tails() {
    assert_eq!(ks(&[0, 0], &[1, 1]), (2, 2u32.into(), 6u32.into()));
    assert_eq!(ks(&[0, 1], &[0, 1]), (0, 6u32.into(), 6u32.into()));
}
