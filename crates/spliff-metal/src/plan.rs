//! Compile a sequence of scratch-wire updates into bounded SRAM windows.
//! A window imports only wires read before their first local definition.
//! Preserve RAW, WAR and WAW edges, including aliasing SkipAdd operands.
use crate::runtime::Buffer;
use spliff_core::{b4, B4Ring, BitSliceOp, TableSpec, B4_RANK};

const SLOTS: usize = 8192;
const _: () = assert!(SLOTS <= u16::MAX as usize);

fn instruction(op: &BitSliceOp) -> ([u32; 10], usize, usize) {
    use BitSliceOp::*;
    match *op {
        Hint { dst, hint_idx } => ([0, dst, hint_idx, 0, 0, 0, 0, 0, 0, 0], 1, 0),
        And { dst, a, b } => ([1, dst, a, b, 0, 0, 0, 0, 0, 0], 1, 2),
        Xor { dst, a, b } => ([2, dst, a, b, 0, 0, 0, 0, 0, 0], 1, 2),
        Not { dst, a } => ([3, dst, a, 0, 0, 0, 0, 0, 0, 0], 1, 1),
        Maj3 { dst, a, b, c } => ([4, dst, a, b, c, 0, 0, 0, 0, 0], 1, 3),
        PopCount { .. } => unreachable!("lowered before scheduling"),
        // SREL opcode 6 lowers to doubled triples. Internal opcode 7
        // reads each plane once and returns the parity and majority.
        SkipAdd {
            dst_lo,
            dst_hi,
            inputs: [a, x, b, y, c, z, 0],
        } if (a, b, c) == (x, y, z) => ([7, dst_lo, dst_hi, a, b, c, 0, 0, 0, 0], 2, 3),
        SkipAdd {
            dst_lo,
            dst_hi,
            inputs: [a, b, c, d, e, f, g],
        } => ([5, dst_lo, dst_hi, a, b, c, d, e, f, g], 2, 7),
    }
}

pub fn windows(t: &TableSpec) -> Vec<u32> {
    use spliff_core::srel::{POPCOUNT_SCRATCH, POPCOUNT_WINDOW};
    let schedule = t.lower_popcounts().expect("validated trace");
    let first = 2 + t.public_ties;
    if schedule.is_empty() {
        return vec![first, t.num_wires];
    }
    let mut data = Vec::with_capacity(3 * schedule.len());
    // Validation requires a definition before every read. Only gaps
    // in the exported planes need clearing when a slot is reused.
    data.extend([0, 0]);
    let mut exported = vec![false; (t.num_wires - first) as usize];
    let mut slots = vec![usize::MAX; t.num_wires as usize + POPCOUNT_SCRATCH];
    let mut wires = Vec::new();
    let mut loads = Vec::new();
    let mut levels = Vec::<(usize, usize)>::new();
    let mut instructions = Vec::new();
    let mut written = vec![0; SLOTS];
    let mut read = vec![0; SLOTS];
    let mut ops = schedule.iter().peekable();
    while ops.peek().is_some() {
        levels.clear();
        while let Some(op) = ops.peek() {
            let (mut code, outputs, inputs) = instruction(op);
            let end = 1 + outputs + inputs;
            if wires.len() + end - 1 > SLOTS
                || (code[1] == t.num_wires && wires.len() + POPCOUNT_WINDOW > SLOTS)
            {
                break;
            }
            ops.next();
            for i in &mut code[1..end] {
                let slot = &mut slots[*i as usize];
                if *slot == usize::MAX {
                    *slot = wires.len();
                    wires.push(*i);
                }
                *i = *slot as u32;
            }
            let mut depth = 0;
            for &i in &code[1..end] {
                depth = depth.max(written[i as usize]);
            }
            for &i in &code[1..=outputs] {
                depth = depth.max(read[i as usize]);
            }
            for &i in &code[1 + outputs..end] {
                let k = i as usize;
                if written[k] == 0 && read[k] == 0 {
                    loads.push([i, wires[k]]);
                }
                read[k] = read[k].max(depth + 1);
            }
            for &i in &code[1..=outputs] {
                written[i as usize] = depth + 1;
            }
            // Pair 13-bit window slots. Hint indices retain their full
            // 32 bits in word 1, whose upper operand is always zero.
            let words = end.div_ceil(2).max(2);
            let packed: [u32; 5] = std::array::from_fn(|j| code[2 * j] | (code[2 * j + 1] << 16));
            if levels.len() == depth {
                levels.push((0, 0));
            }
            let (count, width) = &mut levels[depth];
            *count += 1;
            *width = (*width).max(words);
            instructions.push((depth, packed, words));
        }
        let header = data.len();
        data.extend([loads.len() as u32, levels.len() as u32, 0]);
        data.extend(loads.drain(..).flatten());
        // Each level has one contiguous array per operand pair. Distinct
        // destinations bound the count by SLOTS, even on a long schedule.
        for level in &mut levels {
            let (count, width) = *level;
            data.push(count as u32 | (width as u32) << 16);
            *level = (data.len(), count);
            data.resize(data.len() + count * width, 0);
        }
        for (depth, packed, words) in instructions.drain(..) {
            let (cursor, pitch) = &mut levels[depth];
            for j in 0..words {
                data[*cursor + j * *pitch] = packed[j];
            }
            *cursor += 1;
        }
        for (i, w) in wires.drain(..).enumerate() {
            if written[i] != 0 && w < t.num_wires {
                exported[(w - first) as usize] = true;
                data.extend([i as u32, w]);
                data[header + 2] += 1;
            }
            written[i] = 0;
            read[i] = 0;
            slots[w as usize] = usize::MAX;
        }
    }
    if let Some(lo) = exported.iter().position(|&set| !set) {
        let hi = exported.iter().rposition(|&set| !set).unwrap();
        data[0] = first + lo as u32;
        data[1] = first + hi as u32 + 1;
    }
    assert!(u32::try_from(data.len()).is_ok());
    data
}

// After five lane exchanges the register number supplies frequency bits
// 0, 1 and 7. Reorder the key once, and undo the permutation at reduction.
fn key_row(out: &mut Buffer, offset: usize, pair: impl Fn(usize) -> [u32; 2]) {
    // Reversing the frequency cancels the reversal of the low five
    // lane bits. The remaining three bits select a block of 32 pairs.
    const BLOCKS: [usize; 8] = [0, 128, 64, 192, 1, 129, 65, 193];
    let mut packed = [[0; 2]; 256];
    for (block, base) in packed.chunks_exact_mut(32).zip(BLOCKS) {
        for (lane, dst) in block.iter_mut().enumerate() {
            *dst = pair(base + 2 * lane);
        }
    }
    out.write_at(offset, packed.as_flattened());
}

/// Reuse the CPU session's bit-reversed Shoup pairs for replay panels.
pub fn prepared_key(out: &mut Buffer, key: &[[u32; 2]]) {
    assert_eq!(key.len() * 2, out.len());
    assert!(key.len().is_multiple_of(256));
    for (i, row) in key.chunks_exact(256).enumerate() {
        key_row(out, i * 512, |f| row[f]);
    }
}

/// Stream natural-order key tiles directly to the same device layout.
pub fn native_key(out: &mut Buffer, first: usize, key: &[B4Ring]) {
    assert!(key.len().is_multiple_of(B4_RANK));
    for (i, ring) in key.chunks_exact(B4_RANK).enumerate() {
        let start = (first + i) * 2 * b4::IMAGE;
        for (rank, k) in ring.iter().enumerate() {
            let offset = start + rank * 512;
            key_row(out, offset, |f| {
                b4::shoup(k.p1[(f as u8).reverse_bits() as usize], b4::PRIMES[0])
            });
            key_row(out, offset + b4::IMAGE, |f| {
                b4::shoup(k.p2[(f as u8).reverse_bits() as usize], b4::PRIMES[1])
            });
        }
    }
}

/// Pin the entire canonical descriptor. Alternate schedules, changed
/// public ties or changed product ordering must use the generic evaluator.
pub fn compiled(t: &TableSpec) -> u32 {
    if !matches!((t.public_ties, t.num_hints), (256, 768) | (1600, 1600)) {
        return 0;
    }
    let (name, kind, expected) = match t.num_wires {
        20562 => (
            "sha256",
            2,
            [
                78, 227, 120, 220, 45, 64, 169, 7, 126, 207, 51, 51, 231, 162, 0, 84, 52, 33, 245,
                76, 13, 8, 235, 47, 247, 23, 199, 29, 4, 118, 45, 151,
            ],
        ),
        16090 => (
            "blake3",
            3,
            [
                93, 8, 70, 248, 140, 90, 56, 207, 4, 163, 13, 47, 136, 109, 50, 36, 237, 241, 34,
                211, 208, 27, 252, 155, 206, 52, 222, 57, 14, 109, 201, 96,
            ],
        ),
        103047 => (
            "keccak",
            4,
            [
                22, 198, 0, 157, 9, 211, 85, 0, 64, 26, 244, 30, 218, 204, 155, 195, 163, 10, 147,
                177, 57, 45, 14, 25, 194, 113, 62, 17, 108, 46, 118, 84,
            ],
        ),
        102724 => (
            "keccak",
            4,
            [
                79, 19, 100, 132, 161, 205, 108, 51, 230, 211, 128, 179, 218, 139, 16, 121, 108,
                81, 52, 147, 231, 209, 63, 217, 35, 179, 187, 248, 76, 37, 151, 252,
            ],
        ),
        64260 => (
            "sha256",
            1,
            [
                139, 12, 95, 89, 185, 78, 180, 133, 251, 102, 177, 93, 57, 245, 120, 164, 254, 231,
                127, 186, 104, 211, 123, 16, 209, 81, 172, 206, 158, 15, 124, 25,
            ],
        ),
        20465 => (
            "sha256",
            2,
            [
                168, 254, 99, 105, 227, 124, 111, 77, 188, 80, 216, 219, 232, 103, 24, 124, 243,
                234, 220, 77, 35, 80, 218, 176, 182, 173, 132, 70, 131, 52, 39, 28,
            ],
        ),
        15962 => (
            "blake3",
            3,
            [
                3, 207, 105, 218, 228, 78, 216, 71, 199, 235, 84, 101, 7, 77, 67, 118, 207, 143,
                101, 201, 145, 7, 57, 37, 187, 215, 186, 62, 218, 253, 195, 151,
            ],
        ),
        _ => return 0,
    };
    let bundle = spliff_core::SrelBundle {
        name: name.into(),
        tables: vec![t.clone()],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    if bundle.vk_digest() == expected {
        kind
    } else {
        0
    }
}
