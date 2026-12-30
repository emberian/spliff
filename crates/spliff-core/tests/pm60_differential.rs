//! Independent scalar oracles for the PM60 kernels. Keep the random stream
//! identical on 32- and 64-bit targets, including the Wasm SIMD build.
use spliff_core::{
    codec::{rice_pack, rice_unpack, rice_unpack_with_norm, MAX_UNARY_Q},
    field::{inner60, red128_p60, transform_ring60, Ring60, Slot8, P60, TWISTS},
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn ring(&mut self) -> Ring60 {
        core::array::from_fn(|_| match self.next() & 15 {
            0 => 0,
            1 => 1,
            2 => P60 - 1,
            _ => self.next() % P60,
        })
    }
}

fn reduce(x: u128) -> u64 {
    (x % u128::from(P60)) as u64
}

fn schoolbook(a: &[u64], b: &[u64], twist: u64) -> [u64; 8] {
    let mut p = [0u128; 15];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            p[i + j] += u128::from(x) * u128::from(y);
        }
    }
    core::array::from_fn(|i| {
        let h = if i < 7 { reduce(p[i + 8]) } else { 0 };
        reduce(p[i] + u128::from(twist) * u128::from(h))
    })
}

fn scalar_inner(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    let mut out = [0; 64];
    for (x, y) in a.iter().zip(b) {
        for (s, w) in TWISTS.into_iter().enumerate() {
            let r = s * 8..s * 8 + 8;
            let p = schoolbook(&x[r.clone()], &y[r.clone()], w);
            for (z, v) in out[r].iter_mut().zip(p) {
                *z = (*z + v) % P60;
            }
        }
    }
    out
}

// Direct evaluation at each twist and its inverse Vandermonde matrix.
// No butterflies, lazy reductions or Shoup multipliers in the oracle.
fn direct(x: Ring60, inverse: bool) -> Ring60 {
    let mut out = [0u128; 64];
    for (s, w) in TWISTS.into_iter().enumerate() {
        let mut power = 1;
        let root = if inverse {
            // w^8 = -1, so w^-1 = -w^7
            (0..7).fold(P60 - 1, |v, _| reduce(v as u128 * w as u128))
        } else {
            w
        };
        for degree in 0..8 {
            for j in 0..8 {
                let (a, b) = (8 * degree + j, 8 * s + j);
                let (src, dst) = if inverse { (b, a) } else { (a, b) };
                out[dst] += x[src] as u128 * power as u128;
            }
            power = reduce(power as u128 * root as u128);
        }
    }
    let scale = if inverse { (7 * P60 + 1) / 8 } else { 1 };
    out.map(|v| reduce(reduce(v) as u128 * scale as u128))
}

#[test]
fn pm60_random_and_maximal_tiles() {
    let mut rng = Rng(0x9f8e_ef8d_0372_20b9);
    for trial in 0..1000 {
        let n = trial % 131;
        let mut rings = || (0..n).map(|_| rng.ring()).collect::<Vec<_>>();
        let a = rings();
        let b = rings();
        assert_eq!(inner60(&a, &b), scalar_inner(&a, &b), "trial {trial} n={n}");
        let x = rng.ring();
        let y = rng.ring();
        for inverse in [false, true] {
            let mut z = x;
            transform_ring60(&mut z, inverse);
            assert_eq!(z, direct(x, inverse), "trial {trial} inverse={inverse}");
        }
        let a = Slot8(x[..8].try_into().unwrap());
        let b = Slot8(y[..8].try_into().unwrap());
        for w in [TWISTS[trial % 8], 0, 1, P60 - 1, rng.next() % P60] {
            assert_eq!(a.mul_twisted(b, w).0, schoolbook(&a.0, &b.0, w));
        }
        let wide = ((rng.next() as u128) << 64) | rng.next() as u128;
        assert_eq!(red128_p60(wide), reduce(wide));
    }

    for x in [[0; 64], [1; 64], [P60 - 1; 64]] {
        // SIMD inner60 has its own paired-slot path. Exercise the scalar
        // Karatsuba leaves at their maximum directly on that target too.
        let slot = Slot8([x[0]; 8]);
        for twist in TWISTS {
            assert_eq!(
                slot.mul_twisted(slot, twist).0,
                schoolbook(&slot.0, &slot.0, twist)
            );
        }
        for inverse in [false, true] {
            let mut z = x;
            transform_ring60(&mut z, inverse);
            assert_eq!(z, direct(x, inverse));
        }
        let a = vec![x; 130];
        let product = scalar_inner(&a[..1], &a[..1]);
        for n in 0..=130 {
            let want = product.map(|v| reduce(v as u128 * n as u128));
            assert_eq!(inner60(&a[..n], &a[..n]), want, "constant {} n={n}", x[0]);
        }
    }
}

fn bitwise(
    bytes: &[u8],
    count: usize,
    k: u32,
    bound: i64,
    limit: u128,
) -> Option<(Vec<i64>, u128)> {
    if k >= 64 || bound < 0 {
        return None;
    }
    let mut pos = 0;
    let mut read = || {
        let bit = (*bytes.get(pos / 8)? >> (pos % 8)) & 1;
        pos += 1;
        Some(u64::from(bit))
    };
    let mut out = Vec::new();
    let mut norm = 0u128;
    for _ in 0..count {
        let mut zz = 0u128;
        for j in 0..k {
            zz |= u128::from(read()?) << j;
        }
        let mut q = 0;
        while read()? != 0 {
            q += 1;
            if q > MAX_UNARY_Q {
                return None;
            }
        }
        zz += u128::from(q) << k;
        let zz = u64::try_from(zz).ok()?;
        let x = if zz % 2 == 0 {
            (zz / 2) as i64
        } else {
            -1 - (zz / 2) as i64
        };
        if x.unsigned_abs() > bound as u64 {
            return None;
        }
        norm = norm.checked_add(u128::from(x.unsigned_abs()).pow(2))?;
        out.push(x);
    }
    if pos.div_ceil(8) != bytes.len()
        || (pos % 8 != 0 && bytes[pos / 8] >> (pos % 8) != 0)
        || norm > limit
    {
        return None;
    }
    Some((out, norm))
}

#[test]
fn rice_random_and_malformed() {
    let mut rng = Rng(0x7cc9_0d8b_9e32_11ad);
    for trial in 0..1000 {
        let n = trial % 131;
        let k = (trial % 64) as u32;
        let input: Vec<i64> = (0..n)
            .map(|i| {
                let q = match i % 7 {
                    0 => 0,
                    1 => 24,
                    _ => rng.next() % 25,
                };
                let zz = ((q.min(u64::MAX >> k) << k) | (rng.next() & ((1 << k) - 1)))
                    .min((1u64 << 60) - 1);
                ((zz >> 1) as i64) ^ -((zz & 1) as i64)
            })
            .collect();
        let mut bytes = rice_pack(&input, k).unwrap();
        let norm = input
            .iter()
            .map(|x| u128::from(x.unsigned_abs()).pow(2))
            .sum::<u128>();
        let bound = input.iter().map(|x| x.abs()).max().unwrap_or(0);
        let check = |bytes: &[u8], b: i64, m: u128| {
            let want = bitwise(bytes, n, k, b, m);
            assert_eq!(
                rice_unpack_with_norm(bytes, n, k, b, m),
                want,
                "n={n} k={k}"
            );
            assert_eq!(rice_unpack(bytes, n, k, b, m), want.map(|v| v.0));
        };
        check(&bytes, bound, norm);
        assert_eq!(rice_unpack(&bytes, n, k, bound, norm), Some(input));
        check(&bytes, bound - 1, norm);
        check(&bytes, bound, norm.saturating_sub(1));
        if !bytes.is_empty() {
            check(&bytes[..bytes.len() - 1], i64::MAX, u128::MAX);
            let i = (rng.next() % bytes.len() as u64) as usize;
            bytes[i] ^= 1 << (rng.next() % 8);
            check(&bytes, i64::MAX, u128::MAX);
        }
        bytes.push(0);
        check(&bytes, i64::MAX, u128::MAX);
    }
    for k in [0, 1, 24, 30, 32, 33, 59, 60, 63, 64] {
        for b in [[255; 12], [0; 12], [127; 12]] {
            for n in 0..=b.len() {
                assert_eq!(
                    rice_unpack_with_norm(&b[..n], 1, k, i64::MAX, u128::MAX),
                    bitwise(&b[..n], 1, k, i64::MAX, u128::MAX)
                );
            }
        }
    }
    for input in [vec![i64::MAX], vec![i64::MIN], vec![i64::MAX; 5]] {
        let bytes = rice_pack(&input, 63).unwrap();
        assert_eq!(
            rice_unpack_with_norm(&bytes, input.len(), 63, i64::MAX, u128::MAX),
            bitwise(&bytes, input.len(), 63, i64::MAX, u128::MAX)
        );
    }
}
