//! Public matrix samples from ARM64 StreamMatrix36::expand_poly.
//! For each (id, rank) and ring r, use key id + 4096 * (r / 2048)
//! with domain "sparkprove/r36/matrix/v4". Concatenate the 64 little
//! endian u64s for rows 0..rank at r % 2048, in that order.
#[path = "../../src/wasm/stream.rs"]
mod stream;
mod cap {
    pub const Q: u64 = (1 << 36) - 303;
}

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
