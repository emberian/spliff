//! Four consecutive blocks of the keyed BLAKE3 XOF of an empty message.
//! Gate coefficients use long independent streams with a zero message
//! schedule. Short draws and rejection retries use the regular reader.
use crate::field::{F, P};
use core::arch::wasm32::*;

#[inline(always)]
fn mix(mut a: v128, mut b: v128, mut c: v128, mut d: v128) -> [v128; 4] {
    a = u32x4_add(a, b);
    d = v128_xor(d, a);
    d = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(d, d);
    c = u32x4_add(c, d);
    b = v128_xor(b, c);
    b = v128_or(u32x4_shr(b, 12), u32x4_shl(b, 20));
    a = u32x4_add(a, b);
    d = v128_xor(d, a);
    d = i8x16_shuffle::<1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12>(d, d);
    c = u32x4_add(c, d);
    b = v128_xor(b, c);
    b = v128_or(u32x4_shr(b, 7), u32x4_shl(b, 25));
    [a, b, c, d]
}

// The raw path uses the same counter stream for large sequential
// transcript draws, retaining all 64 bits of every word.
pub fn blocks(seed: &[u8; 32], first: u64, buf: &mut [u8]) {
    assert_eq!(buf.len() % 256, 0);
    generate::<false>(seed, first, buf);
}

fn generate<const FIELD: bool>(seed: &[u8; 32], first: u64, buf: &mut [u8]) -> bool {
    let key: [v128; 8] = std::array::from_fn(|i| {
        u32x4_splat(u32::from_le_bytes(seed[4 * i..][..4].try_into().unwrap()))
    });
    let [a, b, c, d, e, f, g, h] = key;
    let chunks = buf.chunks_exact_mut(256);
    let mut invalid = u64x2_splat(0);
    for (index, out) in chunks.enumerate() {
        let [mut x0, mut x1, mut x2, mut x3, mut x4, mut x5, mut x6, mut x7] = key;
        let mut x8 = u32x4_splat(0x6A09E667);
        let mut x9 = u32x4_splat(0xBB67AE85);
        let mut xa = u32x4_splat(0x3C6EF372);
        let mut xb = u32x4_splat(0xA54FF53A);
        let ctr = first + 4 * index as u64;
        let mut xc = u32x4_add(u32x4_splat(ctr as u32), u32x4(0, 1, 2, 3));
        let mut xd = u32x4_splat((ctr >> 32) as u32);
        if ctr as u32 > u32::MAX - 3 {
            xd = u32x4_sub(xd, u32x4_lt(xc, u32x4_splat(ctr as u32)));
        }
        let mut xe = u32x4_splat(0);
        let mut xf = u32x4_splat(1 | 2 | 8 | 16);
        for _ in 0..7 {
            [x0, x4, x8, xc] = mix(x0, x4, x8, xc);
            [x1, x5, x9, xd] = mix(x1, x5, x9, xd);
            [x2, x6, xa, xe] = mix(x2, x6, xa, xe);
            [x3, x7, xb, xf] = mix(x3, x7, xb, xf);
            [x0, x5, xa, xf] = mix(x0, x5, xa, xf);
            [x1, x6, xb, xc] = mix(x1, x6, xb, xc);
            [x2, x7, x8, xd] = mix(x2, x7, x8, xd);
            [x3, x4, x9, xe] = mix(x3, x4, x9, xe);
        }
        let mut store = |at: usize, u, v, s, t| {
            let l = i32x4_shuffle::<0, 4, 1, 5>(u, v);
            let r = i32x4_shuffle::<0, 4, 1, 5>(s, t);
            let h = i32x4_shuffle::<2, 6, 3, 7>(u, v);
            let k = i32x4_shuffle::<2, 6, 3, 7>(s, t);
            for (j, z) in [
                i64x2_shuffle::<0, 2>(l, r),
                i64x2_shuffle::<1, 3>(l, r),
                i64x2_shuffle::<0, 2>(h, k),
                i64x2_shuffle::<1, 3>(h, k),
            ]
            .into_iter()
            .enumerate()
            {
                let z = if FIELD {
                    let v = u64x2_shr(z, 3);
                    invalid = v128_or(invalid, i64x2_gt(v, u64x2_splat(P - 1)));
                    v
                } else {
                    z
                };
                // Four two-word stores per eight-word output block.
                unsafe { v128_store(out.as_mut_ptr().add(8 * (j * 8 + at)).cast(), z) }
            }
        };
        store(
            0,
            v128_xor(x0, x8),
            v128_xor(x1, x9),
            v128_xor(x2, xa),
            v128_xor(x3, xb),
        );
        store(
            2,
            v128_xor(x4, xc),
            v128_xor(x5, xd),
            v128_xor(x6, xe),
            v128_xor(x7, xf),
        );
        store(
            4,
            v128_xor(x8, a),
            v128_xor(x9, b),
            v128_xor(xa, c),
            v128_xor(xb, d),
        );
        store(
            6,
            v128_xor(xc, e),
            v128_xor(xd, f),
            v128_xor(xe, g),
            v128_xor(xf, h),
        );
    }
    v128_any_true(invalid)
}

pub fn fill(seed: &[u8; 32], dst: &mut [F]) {
    // F is transparent over three u64s. Every bit pattern is valid
    // during the fill and only canonical values leave this function.
    let buf = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(dst))
    };
    let invalid = generate::<true>(seed, 0, buf);
    let words =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u64>(), 3 * dst.len()) };
    let mut pos = words.len() / 32 * 32;
    if invalid {
        pos = words[..pos].iter().position(|&x| x >= P).unwrap();
    }
    if pos != words.len() {
        let mut reader = blake3::Hasher::new_keyed(seed).finalize_xof();
        reader.set_position(8 * pos as u64);
        for x in &mut words[pos..] {
            loop {
                let mut b = [0; 8];
                reader.fill(&mut b);
                *x = u64::from_le_bytes(b) >> 3;
                if *x < P {
                    break;
                }
            }
        }
    }
}
