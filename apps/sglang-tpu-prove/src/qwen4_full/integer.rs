//! Integer transition primitives. These use explicit bilinear terms so the
//! ordinary positive-cone product and linear transposes see every lookup.
//! The FP32 checkpoint trace cannot supply these intermediate wires.
use crate::positive_cone::{Cone, Wire, EXP_TABLE, SILU_TABLE};

fn slack(c: &mut Cone, x: i64, sign: i32) {
    // At width 8192 the upper slack can exceed i32::MAX. Split it before
    // narrowing, and keep the whole residual below the circuit modulus.
    let lo = c.alloc((x & 65535) as i32, 16, 0);
    let hi = c.alloc((x >> 16) as i32, 16, 0);
    c.lin(lo, sign);
    c.lin(hi, sign * 65536);
}

// Signed INT8 row, with one unit of regularization per channel. Use a
// constrained constant for d*2^20 since the gate constant is signed i32.
pub fn rms(c: &mut Cone, row: &[Wire]) -> Vec<Wire> {
    let d = row.len() as i32;
    assert!((1..=8192).contains(&d));
    let s = d + row.iter().map(|w| w.x * w.x).sum::<i32>();
    let target = i64::from(d) << 20;
    let a = (target / i64::from(s)).isqrt();
    let bound = c.alloc(1 << 20, 21, 0);
    c.equation(&[(bound, 1)], -(1 << 20));
    let sum = c.alloc(s, 28, 0);
    for &x in row {
        c.prod(x, x, 1);
    }
    c.equation(&[(sum, -1)], d);
    let inv = c.alloc(a as i32, 11, 0);
    let square = c.alloc((a * a) as i32, 21, 0);
    c.prod(inv, inv, 1);
    c.equation(&[(square, -1)], 0);
    c.prod(square, sum, 1);
    slack(c, target - a * a * i64::from(s), 1);
    c.equation(&[(bound, -d)], 0);
    c.prod(square, sum, 1);
    c.prod(inv, sum, 2);
    slack(c, (a + 1).pow(2) * i64::from(s) - target - 1, -1);
    c.equation(&[(sum, 1), (bound, -d)], -1);
    row.iter()
        .map(|&x| {
            let z = c.int(x.x * inv.x, 19);
            c.prod(x, inv, 1);
            c.equation(&[(z, -1)], 0);
            c.rq(z, 6)
        })
        .collect()
}

// Round halves toward positive infinity. A 29-bit signed accumulator
// covers the inclusive worst case 8192 * (-128) * (-128). The multiplier
// is an unsigned Q0.16 cell. Never put their 45-bit product into an i32.
pub fn requantize(c: &mut Cone, dot: Wire, multiplier: Wire) -> Wire {
    let n = i64::from(dot.x) * i64::from(multiplier.x) + 32768;
    let q = (n >> 16) as i32;
    let z = c.int(q.clamp(-128, 127), 8);
    let r = c.alloc((n & 65535) as i32, 16, 0);
    let a = c.alloc((q - 127).max(0), 29, 0);
    let b = c.alloc((-128 - q).max(0), 29, 0);
    c.prod(dot, multiplier, 1);
    c.equation(&[(z, -65536), (a, -65536), (b, 65536), (r, -1)], 32768);
    c.prod(a, z, 1);
    c.equation(&[(a, -127)], 0);
    c.prod(b, z, 1);
    c.equation(&[(b, 128)], 0);
    z
}

pub fn lookup(c: &mut Cone, x: Wire, silu: bool) -> Wire {
    let index = (x.x + 128) as usize;
    let tab = if silu { &SILU_TABLE } else { &EXP_TABLE };
    let y = if silu {
        c.int(tab[index], 8)
    } else {
        c.alloc(tab[index], 13, 0)
    };
    let mut selectors = [[Wire::default(); 16]; 2];
    for (axis, row) in selectors.iter_mut().enumerate() {
        for (i, bit) in row.iter_mut().enumerate() {
            *bit = c.alloc(i32::from(i == (index >> (axis * 4)) & 15), 1, 0);
            c.lin(*bit, 1);
        }
        c.end(-1);
    }
    for (i, &lo) in selectors[0].iter().enumerate() {
        c.lin(lo, i as i32);
        c.lin(selectors[1][i], (i * 16) as i32);
    }
    c.equation(&[(x, -1)], -128);
    for (i, &hi) in selectors[1].iter().enumerate() {
        for (j, &lo) in selectors[0].iter().enumerate() {
            let v = tab[16 * i + j];
            if v != 0 {
                c.prod(hi, lo, v);
            }
        }
    }
    c.equation(&[(y, -1)], 0);
    y
}

fn dot(c: &mut Cone, a: &[Wire], b: &[Wire]) -> Wire {
    assert_eq!(a.len(), b.len());
    let mut sum = 0;
    for (&x, &y) in a.iter().zip(b) {
        c.prod(x, y, 1);
        sum += x.x * y.x;
    }
    let value = c.int(sum, 24);
    c.equation(&[(value, -1)], 0);
    value
}

// One query head after the positional transform, in units of 1/16.
// The 2048-token indexer budget covers the entire 64-token prefix. Keys
// and values alias head floor(h/8) and the same cells at earlier times.
pub fn attention(
    c: &mut Cone,
    position: usize,
    head: usize,
    q: &[Wire; 256],
    keys: &[[[Wire; 256]; 2]],
    values: &[[[Wire; 256]; 2]],
) -> Vec<Wire> {
    assert!(head < 16 && position < 64 && position < keys.len() && position < values.len());
    let kv = head / 8;
    let mut exp = Vec::with_capacity(position + 1);
    for key in &keys[..=position] {
        let raw = dot(c, q, &key[kv]);
        let score = c.rq(raw, 8);
        exp.push(lookup(c, score, false));
    }
    let z = c.alloc(exp.iter().map(|x| x.x).sum(), 19, 0);
    for &e in &exp {
        c.lin(e, 1);
    }
    c.equation(&[(z, -1)], 0);
    let mut probabilities = Vec::with_capacity(exp.len());
    for e in exp {
        let n = 127 * e.x;
        let p = c.alloc(n / z.x, 7, 0);
        let r = c.alloc(n % z.x, 19, 0);
        let complement = c.alloc(z.x - 1 - r.x, 19, 0);
        c.prod(p, z, 1);
        c.equation(&[(r, 1), (e, -127)], 0);
        c.equation(&[(r, 1), (complement, 1), (z, -1)], 1);
        probabilities.push(p);
    }
    (0..256)
        .map(|j| {
            let mut n = 0;
            for (&p, v) in probabilities.iter().zip(values) {
                c.prod(p, v[kv][j], 1);
                n += p.x * v[kv][j].x;
            }
            let y = c.int((n + 63).div_euclid(127), 8);
            let r = c.alloc((n + 63).rem_euclid(127), 7, 0);
            c.equation(&[(y, -127), (r, -1)], 63);
            let rest = c.alloc(126 - r.x, 7, 0);
            c.equation(&[(r, 1), (rest, 1)], -126);
            y
        })
        .collect()
}

// One value coordinate of a 128 x 128 recurrent head. Q and K are signed
// Q0.7, beta and decay are unsigned Q0.8. State and V share the same scale.
// At t=0 no free initial state is allocated. All other steps reuse the
// previous output wires. Saturate at each conversion to a signed byte.
pub fn delta_step(
    c: &mut Cone,
    prev: Option<&[Wire; 128]>,
    q: &[Wire; 128],
    key: &[Wire; 128],
    v: Wire,
    beta: Wire,
    decay: Wire,
) -> ([Wire; 128], Wire) {
    let old: [Wire; 128] = std::array::from_fn(|i| {
        let x = c.int(prev.map_or(0, |s| s[i].x * decay.x), 17);
        if let Some(s) = prev {
            c.prod(s[i], decay, 1);
        }
        c.equation(&[(x, -1)], 0);
        c.rq(x, 8)
    });
    let prediction = dot(c, key, &old);
    let pred = c.rq(prediction, 7);
    let err = c.int((v.x - pred.x) * beta.x, 17);
    c.prod(v, beta, 1);
    c.prod(pred, beta, -1);
    c.equation(&[(err, -1)], 0);
    let update = c.rq(err, 8);
    let next: [Wire; 128] = std::array::from_fn(|i| {
        let acc = c.int(128 * old[i].x + key[i].x * update.x, 17);
        c.prod(key[i], update, 1);
        c.equation(&[(old[i], 128), (acc, -1)], 0);
        c.rq(acc, 7)
    });
    let y = dot(c, q, &next);
    (next, c.rq(y, 7))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{positive_cone::Mode, qwen4::choices::check};

    fn mutate(c: &mut Cone, i: usize) {
        assert!(check(c).is_ok());
        c.values[i] ^= 1;
        assert!(check(c).is_err(), "accepted change to cell {i}");
        c.values[i] ^= 1;
    }

    #[test]
    fn rms_brackets_at_checkpoint_widths() {
        for d in [128, 256, 2048, 8192] {
            for x in [-128, -1, 0, 127] {
                let mut c = Cone::new(Mode::Prove);
                let row: Vec<_> = (0..d).map(|_| c.int(x, 8)).collect();
                let y = rms(&mut c, &row);
                let a = i64::from(c.values[d + 2]);
                let s = i64::from(1 + x * x) * d as i64;
                let bound = (d as i64) << 20;
                assert!(a * a * s <= bound && bound < (a + 1).pow(2) * s);
                assert_eq!(
                    i64::from(y[d - 1].x),
                    ((i64::from(x) * a + 32) >> 6).clamp(-128, 127)
                );
                for i in d..d + 8 {
                    mutate(&mut c, i);
                }
            }
        }
    }

    #[test]
    fn scale_remainder_and_saturation() {
        for x in [-134217728, -257, -3, -1, 0, 1, 3, 255, 134217728] {
            for scale in [0, 1, 32768, 65535] {
                let mut c = Cone::new(Mode::Prove);
                let dot = c.int(x, 29);
                let mult = c.alloc(scale, 16, 0);
                let z = requantize(&mut c, dot, mult);
                let q = (i64::from(x) * i64::from(scale) + 32768).div_euclid(65536);
                assert_eq!(i64::from(z.x), q.clamp(-128, 127));
                for i in 2..c.values.len() {
                    mutate(&mut c, i);
                }
            }
        }
    }

    #[test]
    fn every_lookup_and_selector() {
        for silu in [false, true] {
            let mut public = Cone::new(Mode::Verify);
            let x = public.int(0, 8);
            lookup(&mut public, x, silu);
            for i in 0..256 {
                let mut c = Cone::new(Mode::Prove);
                let x = c.int(i as i32 - 128, 8);
                let y = lookup(&mut c, x, silu);
                assert_eq!(y.x, if silu { SILU_TABLE[i] } else { EXP_TABLE[i] });
                assert_eq!(c.linear, public.linear);
                assert_eq!(c.products, public.products);
                for j in 0..c.values.len() {
                    mutate(&mut c, j);
                }
            }
        }
    }

    #[test]
    fn causal_kv_groups_and_prefix() {
        let mut c = Cone::new(Mode::Prove);
        let q = [c.int(16, 8); 256];
        let keys = vec![[[c.int(16, 8); 256]; 2]; 64];
        let values: Vec<_> = (0..64)
            .map(|i| [[c.int(1, 8); 256], [c.int(i * 2, 8); 256]])
            .collect();
        let y = attention(&mut c, 0, 7, &q, &keys, &values);
        assert_eq!(y[0].x, 1);
        let y = attention(&mut c, 1, 8, &q, &keys, &values);
        assert_eq!(y[0].x, 1);
        let future = values[2][1][0].i as usize;
        c.values[future] += 1;
        assert!(check(&c).is_ok());
        c.values[future] -= 1;
        mutate(&mut c, values[1][1][0].i as usize);
        let y = attention(&mut c, 63, 15, &q, &keys, &values);
        assert_eq!(y[255].x, (63 * 64 + 63) / 127);
        mutate(&mut c, y[255].i as usize);
    }

    #[test]
    fn recurrent_state_reuses_previous_wires() {
        let mut c = Cone::new(Mode::Prove);
        let mut q = [c.int(0, 8); 128];
        q[1] = c.int(64, 8);
        let v = c.int(64, 8);
        let rate = c.alloc(128, 8, 0);
        let (prev, first) = delta_step(&mut c, None, &q, &q, v, rate, rate);
        let (state, next) = delta_step(&mut c, Some(&prev), &q, &q, v, rate, rate);
        assert_eq!((prev[1].x, first.x), (16, 8));
        assert_eq!((state[1].x, next.x), (23, 12));
        mutate(&mut c, prev[1].i as usize);
        mutate(&mut c, next.i as usize);
    }
}
