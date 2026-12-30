//! Exercise the same scalar arithmetic as the SIMD128 verifier on a
//! native test host with a full-width modular reference.
mod field {
    pub const P: u64 = (1 << 61) - 49663;
    pub fn red(x: u64) -> u64 {
        assert!(x < 2 * P);
        if x >= P {
            x - P
        } else {
            x
        }
    }
}
#[path = "../../src/wasm/limbs.rs"]
mod limbs;
use field::P;

#[test]
fn split_contraction() {
    let mut rng = blake3::Hasher::new().finalize_xof();
    let mut draw = || {
        let mut buf = [0; 8];
        rng.fill(&mut buf);
        u64::from_le_bytes(buf) % P
    };
    for n in [1, 7, 8, 255, 511, 512] {
        for trial in 0..64 {
            let mut sums = [0u64; 6];
            let mut expected = 0u128;
            for _ in 0..n {
                let (x, y) = match trial {
                    0 => (P - 1, P - 1),
                    1 => (P - 1, 0),
                    _ => (draw(), draw()),
                };
                for j in 0..3 {
                    let w = (y >> (21 * j)) & 0x1fffff;
                    sums[j * 2] += (x & 0xffffffff) * w;
                    sums[j * 2 + 1] += (x >> 32) * w;
                }
                expected = (expected + x as u128 * y as u128) % P as u128;
            }
            assert_eq!(limbs::finish(sums), expected as u64);
        }
    }
    for _ in 0..10000 {
        let a = [draw(), draw(), draw()];
        let b = [draw(), draw(), draw()];
        let expected = a
            .iter()
            .zip(b)
            .map(|(&x, y)| x as u128 * y as u128)
            .sum::<u128>();
        assert_eq!(limbs::product(a, b), (expected % P as u128) as u64);
    }
}

#[test]
fn cubic_product_extremes() {
    // The sum of the three products of half sums can wrap. Removing
    // the diagonal terms must still recover the exact mixed product.
    let edges = [0, 1, (1 << 31) - 1, 1 << 31, P - 1];
    for x in edges {
        for y in edges {
            let v = x as u128 * y as u128;
            assert_eq!(limbs::product([x], [y]), (v % P as u128) as u64);
            assert_eq!(limbs::product([x; 3], [y; 3]), (3 * v % P as u128) as u64);
        }
    }
}
