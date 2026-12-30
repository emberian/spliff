//! Integer operators for the signed-byte execution. The checkpoint's
//! Q4ROWS01 FP32 trace cannot be substituted for these intermediate wires.
use crate::Result;

// Enclose exp(-n/16). Alternating partial sums 16 and 17 at -n/256
// bracket the result before four squarings. Round outwards throughout.
const U: u128 = 1 << 48;
const fn bounds(n: u128) -> (u128, u128) {
    let (mut lower, mut upper) = (U, U);
    let (mut a, mut b) = (U, U);
    let mut k = 1;
    while k <= 17 {
        a = a * n / (256 * k);
        b = (b * n).div_ceil(256 * k);
        if k % 2 == 0 {
            lower += a;
            upper += b
        } else {
            lower -= b;
            if k < 17 {
                upper -= a
            }
        }
        k += 1;
    }
    let mut i = 0;
    while i < 4 {
        lower = lower * lower / U;
        upper = (upper * upper).div_ceil(U);
        i += 1
    }
    (lower, upper)
}
const fn entry(i: usize, silu: bool, t: u128) -> i32 {
    if silu {
        let x = i as i128 - 128;
        let d = (U + t) as i128;
        let n = x * if x < 0 { t } else { U } as i128;
        let y = (2 * n + d).div_euclid(2 * d);
        assert!((2 * y - 1) * d < 2 * n && 2 * n < (2 * y + 1) * d);
        y as i32
    } else {
        let y = ((4096 * t + U / 2) / U) as i32;
        assert!(8192 * t % (2 * U) != U);
        if y < 1 {
            1
        } else {
            y
        }
    }
}
const fn table(silu: bool) -> [[i32; 16]; 16] {
    let mut t = [[0; 16]; 16];
    let mut i = 0usize;
    while i < 256 {
        let (a, b) = bounds(if silu { i.abs_diff(128) } else { 255 - i } as u128);
        let v = entry(i, silu, a);
        assert!(v == entry(i, silu, b));
        t[i / 16][i % 16] = v;
        i += 1;
    }
    t
}
const SILU: [[i32; 16]; 16] = table(true);
const EXP: [[i32; 16]; 16] = table(false);
pub fn lookup(x: i8, silu: bool) -> i32 {
    let i = (128 + x as i32) as usize;
    (if silu { &SILU } else { &EXP })[i / 16][i % 16]
}
fn sat(x: i64) -> i8 {
    x.clamp(-128, 127) as i8
}
pub fn rms(x: &[i8]) -> Result<Vec<i8>> {
    if x.is_empty() || x.len() > 8192 {
        return Err("RMS width".into());
    }
    let d = x.len() as i64;
    let s = d + x.iter().map(|&v| i64::from(v).pow(2)).sum::<i64>();
    let target = d << 20;
    let a = (target / s).isqrt();
    if !(a * a * s <= target && target < (a + 1).pow(2) * s) {
        return Err("RMS bracket".into());
    }
    Ok(x.iter()
        .map(|&v| sat((i64::from(v) * a + 32) >> 6))
        .collect())
}
pub type Kv = [[i8; 256]; 2];
pub fn attention(
    t: usize,
    head: usize,
    q: &[i8; 256],
    keys: &[Kv],
    values: &[Kv],
) -> Result<[i8; 256]> {
    if t >= 64 || head >= 16 || t >= keys.len() || t >= values.len() {
        return Err("attention bounds".into());
    }
    let kv = head / 8;
    let exp: Vec<_> = keys[..=t]
        .iter()
        .map(|k| {
            let dot = q
                .iter()
                .zip(&k[kv])
                .map(|(&x, &y)| x as i64 * y as i64)
                .sum::<i64>();
            lookup(sat((dot + 128) >> 8), false) as i64
        })
        .collect();
    let total = exp.iter().sum::<i64>();
    let mut out = [0i64; 256];
    for (e, v) in exp.iter().zip(values) {
        let p = 127 * e / total;
        if !(0..total).contains(&(127 * e - p * total)) {
            return Err("attention remainder".into());
        }
        for (o, &x) in out.iter_mut().zip(&v[kv]) {
            *o += p * i64::from(x)
        }
    }
    Ok(out.map(|v| sat((v + 63).div_euclid(127))))
}

pub fn cutoff(scores: &[f32], ids: &[u8]) -> Result<[u8; 32]> {
    if scores.len() != 256 || ids.len() != 8 || scores.iter().any(|v| !v.is_finite()) {
        return Err("router encoding".into());
    }
    let better = |a: usize, b: usize| scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    let mut mask = [0u8; 32];
    for (j, &e) in ids.iter().enumerate() {
        let i = e as usize;
        if ids[..j].contains(&e) || j > 0 && !better(ids[j - 1] as usize, i) {
            return Err("router rank".into());
        }
        mask[i / 8] |= 1 << (i % 8);
    }
    let threshold = ids[7] as usize;
    for i in 0..256 {
        if (mask[i / 8] >> (i % 8) & 1 != 0) != (i == threshold || better(i, threshold)) {
            return Err("router cutoff".into());
        }
    }
    Ok(mask)
}
pub fn greedy(scores: &[f32], id: usize) -> Result<()> {
    if scores.len() != 248320
        || id >= scores.len()
        || scores
            .iter()
            .enumerate()
            .any(|(i, &v)| !v.is_finite() || v > scores[id] || v == scores[id] && i < id)
    {
        return Err("greedy argmax".into());
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_lookup_bins_and_prefix() {
        for i in -128i16..128 {
            let v = i as f64 / 16.;
            assert_eq!(
                lookup(i as i8, true),
                (i as f64 / (1. + (-v).exp())).round() as i32
            );
            assert_eq!(
                lookup(i as i8, false),
                ((4096. * (v - 127. / 16.).exp()).round() as i32).max(1)
            );
        }
        assert!(rms(&[-128; 8192]).unwrap().iter().all(|&x| x == -14));
        let q = [16i8; 256];
        let k = [[q; 2]; 64];
        let mut v = [[[1; 256], [3; 256]]; 64];
        v[1][1] = [127; 256];
        assert_eq!(attention(0, 8, &q, &k, &v).unwrap(), [3; 256]);
        assert_eq!(attention(1, 8, &q, &k, &v).unwrap(), [64; 256]);
        assert_eq!(attention(1, 7, &q, &k, &v).unwrap(), [1; 256]);
    }
    #[test]
    fn tie_and_last_index() {
        let mut s = [0.; 256];
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        assert!(cutoff(&s, &ids).is_ok());
        s[255] = 1.;
        assert!(cutoff(&s, &ids).is_err());
        assert!(cutoff(&s, &[255, 0, 1, 2, 3, 4, 5, 6]).is_ok());
        let mut a = vec![-0.; 248320];
        greedy(&a, 0).unwrap();
        assert!(greedy(&a, 1).is_err());
        a[248319] = 1.;
        assert!(greedy(&a, 0).is_err());
        greedy(&a, 248319).unwrap();
    }
}
