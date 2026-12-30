//! Public matrix samples from ARM64 StreamMatrix36::expand_poly.
//! For each (id, rank) and ring r, use key id + 4096 * (r / 2048)
//! with domain "sparkprove/r36/matrix/v4". Concatenate the 64 little
//! endian u64s for rows 0..rank at r % 2048, in that order.
#[path = "../../src/wasm/poly.rs"]
mod poly;
#[path = "../../src/wasm/q36.rs"]
mod q36;
#[path = "../../src/wasm/stream.rs"]
mod stream;

#[test]
fn arm64_stream_across_blocks() {
    let mut bytes = Vec::new();
    for (id, rank) in [(0, 6), (7, 7), (100, 5), (116, 27)] {
        for range in [0..1, 2047..2050, 4096..4097] {
            stream::expand(id, rank, range.start, range.end, |slot| {
                for v in slot {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            });
        }
    }
    assert_eq!(bytes.len(), 115_200);
    assert_eq!(
        blake3::hash(&bytes).to_hex().as_str(),
        "938c4f5d90fd26f1df80503bcc7d6161a362a03bb057339134beff3be9138e5e"
    );
}

// Compare the prepared tables with coefficient-by-coefficient
// multiplication, including growth across stream and dot boundaries.
#[test]
fn matrix_extension_products() {
    const RANK: usize = 2;
    let q = q36::Q as u128;
    let mut m = poly::Matrix::default();
    for (n, shared) in [(31, false), (2051, true), (1025, false)] {
        m.ensure(7, n, RANK);
        let weight = |r: usize, s: usize| {
            std::array::from_fn(|j| {
                let x = r * 37 + (if shared { 0 } else { s * 11 }) + j * 23;
                if x % 3 == 0 {
                    q36::Q - 1
                } else {
                    x as u64
                }
            })
        };
        let actual = m.apply(n, shared, weight);
        let mut expected = vec![[0u64; 8]; 8 * RANK];
        let mut pos = 0;
        stream::expand(7, RANK, 0, n, |a| {
            let b = weight(pos / (8 * RANK), pos % 8);
            let dst = &mut expected[pos % (8 * RANK)];
            for (i, x) in a.into_iter().enumerate() {
                for (j, y) in b.into_iter().enumerate() {
                    let t = x as u128 * y as u128;
                    let u = if i + j < 8 { t } else { t * q36::OMEGA as u128 };
                    let d = &mut dst[(i + j) % 8];
                    *d = ((*d as u128 + u) % q) as u64;
                }
            }
            pos += 1;
        });
        assert_eq!(actual, expected);
    }
}
