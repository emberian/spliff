//! Public-input parsing and the base-field part of the repeated Bin1
//! contraction. No proof acceptance API until the full relation is wired.
#[path = "qwen4/descriptor.rs"]
pub mod descriptor;
const P: u64 = (1 << 61) - 49663;
const MODEL: usize = 68 + 7 * 256 * 8;
const REQUEST: usize = 16 + 64 * 4;
const WIDTH: usize = 1024;
const ROWS: usize = 256;
const MASKS: usize = WIDTH * ROWS / 4;

pub struct Prepared {
    pub image: Box<[u64]>,
    pub geometry: descriptor::Geometry,
}

pub fn prepare_verifier(bytes: &[u8]) -> Option<Prepared> {
    if bytes.len() != MODEL {
        return None;
    }
    let parts = descriptor::layout();
    if !bytes.starts_with(&descriptor::header(&parts)) {
        return None;
    }
    let image: Box<[_]> = bytes[68..]
        .chunks_exact(8)
        .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
        .collect();
    image.iter().all(|&x| x < P).then(|| Prepared {
        image,
        geometry: descriptor::geometry(&parts),
    })
}

pub fn parse_request(bytes: &[u8]) -> Option<[u32; 64]> {
    if bytes.len() != REQUEST || !bytes.starts_with(b"SPREQ001") {
        return None;
    }
    let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    if word(8) != 48 || word(204) != 16 {
        return None;
    }
    let ids = std::array::from_fn(|i| word(12 + 4 * i + 4 * usize::from(i >= 48)));
    ids.iter().all(|&x| x < 248320).then_some(ids)
}

#[inline]
fn fold(x: u64) -> u64 {
    let y = (x & ((1 << 61) - 1)) + (x >> 61) * 49663;
    if y >= P {
        y - P
    } else {
        y
    }
}

#[inline]
fn mul(x: u64, y: u64) -> u64 {
    let z = u128::from(x) * u128::from(y);
    let t = (z & ((1 << 61) - 1)) + (z >> 61) * 49663;
    fold((t as u64 & ((1 << 61) - 1)) + (t >> 61) as u64 * 49663)
}

// A mask pair selects the positive and negative subsets independently.
// Eight canonical elements per lane sum to less than 2^64.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn signed_sum(tables: &[[u64; 256]], mask: &[u8]) -> u64 {
    use core::arch::wasm32::*;
    let mut pair = u64x2_splat(0);
    for j in 0..8 {
        pair = u64x2_add(
            pair,
            u64x2(tables[j][mask[j] as usize], tables[j][mask[j + 8] as usize]),
        );
    }
    fold(fold(u64x2_extract_lane::<0>(pair)) + P - fold(u64x2_extract_lane::<1>(pair)))
}

#[cfg(not(target_arch = "wasm32"))]
fn signed_sum(tables: &[[u64; 256]], mask: &[u8]) -> u64 {
    let (mut pos, mut neg) = (0, 0);
    for j in 0..8 {
        pos += tables[j][mask[j] as usize];
        neg += tables[j][mask[j + 8] as usize];
    }
    fold(fold(pos) + P - fold(neg))
}

/// Evaluate (left ⊗ y)ᵀ (I ⊗ J) (right ⊗ x) over the base field.
/// J is 64 KiB, laid out as plus/minus little-endian mask pairs.
/// The block factors can span the entire column without expanding it.
pub fn contract_bin1(
    masks: &[u8],
    x: &[u64],
    y: &[u64],
    left: &[u64],
    right: &[u64],
) -> Option<u64> {
    if masks.len() != MASKS
        || x.len() != WIDTH
        || y.len() != ROWS
        || left.len() != right.len()
        || left.is_empty()
        || x.iter().chain(y).chain(left).chain(right).any(|&a| a >= P)
    {
        return None;
    }
    let blocks = left
        .iter()
        .zip(right)
        .fold(0, |s, (&a, &b)| fold(s + mul(a, b)));
    let mut tables = vec![[0u64; 256]; WIDTH / 8];
    for (tab, cells) in tables.iter_mut().zip(x.chunks_exact(8)) {
        for (bit, &a) in cells.iter().enumerate() {
            for i in 0..1 << bit {
                tab[(1 << bit) + i] = fold(tab[i] + a);
            }
        }
    }
    let mut total = 0;
    for (&v, row) in y.iter().zip(masks.chunks_exact(WIDTH / 4)) {
        let mut sum = 0;
        for (tabs, mask) in tables.chunks_exact(8).zip(row.chunks_exact(16)) {
            sum = fold(sum + signed_sum(tabs, mask));
        }
        total = fold(total + mul(v, sum));
    }
    Some(mul(total, blocks))
}

#[cfg(target_arch = "wasm32")]
mod abi {
    use super::*;
    use std::cell::RefCell;
    const BLOCKS: usize = (1 << 24) / WIDTH;
    const COEFFS: usize = WIDTH + ROWS + 2 * BLOCKS;
    thread_local! {
        static MODEL_ROOT: RefCell<Option<Prepared>> = const { RefCell::new(None) };
        static DATA: RefCell<Vec<u64>> = RefCell::new(vec![0; MASKS/8 + COEFFS]);
    }
    // One bounded staging area per instance. No host pointers are accepted.
    #[no_mangle]
    pub extern "C" fn input_buffer() -> *mut u64 {
        DATA.with_borrow_mut(|data| data.as_mut_ptr())
    }
    fn bytes(n: usize) -> Vec<u8> {
        DATA.with_borrow(|data| {
            data[..n.div_ceil(8)]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take(n)
                .collect()
        })
    }
    #[no_mangle]
    pub extern "C" fn prepare_verifier(n: usize) -> bool {
        let model = if n == MODEL {
            super::prepare_verifier(&bytes(n))
        } else {
            None
        };
        MODEL_ROOT.replace(model); // Clear stale state on failure too.
        MODEL_ROOT.with_borrow(|m| m.is_some())
    }
    #[no_mangle]
    pub extern "C" fn padded_bits() -> u64 {
        MODEL_ROOT.with_borrow(|m| m.as_ref().map_or(0, |v| v.geometry.padded_bits()))
    }
    #[no_mangle]
    pub extern "C" fn request_well_formed(n: usize) -> bool {
        n == REQUEST
            && MODEL_ROOT.with_borrow(|m| m.is_some())
            && parse_request(&bytes(n)).is_some()
    }
    #[no_mangle]
    pub extern "C" fn bin1_column() -> u64 {
        let masks = bytes(MASKS);
        DATA.with_borrow(|data| {
            let (x, more) = data[MASKS / 8..].split_at(WIDTH);
            let (y, blocks) = more.split_at(ROWS);
            let (left, right) = blocks.split_at(BLOCKS);
            contract_bin1(&masks, x, y, left, right).unwrap_or(u64::MAX)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_public_encodings() {
        let m = include_bytes!("../results/qwen4_35b_packet/qwen4_35b.model");
        let q = include_bytes!("../results/qwen4_35b_packet/qwen4_35b_64tok.req");
        let v = prepare_verifier(m).unwrap();
        assert_eq!(v.image.len(), 1792);
        assert_eq!(v.geometry.weight_bytes, 29_950_207_672);
        assert_eq!(v.geometry.projection_bytes, 963_301_753);
        assert_eq!(v.geometry.choice_bytes, 40_578_496);
        assert_eq!(v.geometry.matrices, 21_125);
        assert_eq!(v.geometry.weight_columns(), 14_282);
        assert_eq!(v.geometry.trace_columns(), 479);
        assert_eq!(v.geometry.padded_bits(), 14_761 * (1_u64 << 24));
        assert!(parse_request(q).is_some());
        let mut bad = *m;
        bad[68..76].copy_from_slice(&P.to_le_bytes());
        assert!(prepare_verifier(&bad).is_none());
        let mut bad = *q;
        bad[268..].copy_from_slice(&248320u32.to_le_bytes());
        assert!(parse_request(&bad).is_none());
    }
    #[test]
    fn shared_block_matches_expanded_product() {
        let mut stream = blake3::Hasher::new().finalize_xof();
        let mut masks = vec![0; MASKS];
        stream.fill(&mut masks);
        let mut draw = |n| {
            (0..n)
                .map(|_| {
                    let mut w = [0; 8];
                    stream.fill(&mut w);
                    u64::from_le_bytes(w) % P
                })
                .collect::<Vec<_>>()
        };
        let (x, y, left, right) = (draw(WIDTH), draw(ROWS), draw(3), draw(3));
        let mut total = 0i128;
        let p = i128::from(P);
        for (&l, &r) in left.iter().zip(&right) {
            for (row, &weight) in masks.chunks_exact(WIDTH / 4).zip(&y) {
                let mut sum = 0i128;
                for (i, &v) in x.iter().enumerate() {
                    let j = (i / 64) * 16 + i % 64 / 8;
                    let bit = |j: usize| i128::from((row[j] >> (i % 8)) & 1);
                    sum += (bit(j) - bit(j + 8)) * i128::from(v);
                }
                total +=
                    (((sum % p) * i128::from(weight) % p) * i128::from(l) % p) * i128::from(r) % p;
            }
        }
        assert_eq!(
            contract_bin1(&masks, &x, &y, &left, &right),
            Some(total.rem_euclid(p) as u64)
        );
    }
}
