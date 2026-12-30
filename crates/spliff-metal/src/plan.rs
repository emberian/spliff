//! Compile a sequence of scratch-wire updates into bounded SRAM windows.
//! A window imports only wires read before their first local definition.
//! Preserve RAW, WAR and WAW edges, including aliasing SkipAdd operands.
use spliff_core::{BitSliceOp, TableSpec};

const SLOTS: usize = 8192;

fn instruction(op: &BitSliceOp) -> ([u32; 10], usize, usize) {
    use BitSliceOp::*;
    match *op {
        Hint { dst, hint_idx } => ([0, dst, hint_idx, 0, 0, 0, 0, 0, 0, 0], 1, 0),
        And { dst, a, b } => ([1, dst, a, b, 0, 0, 0, 0, 0, 0], 1, 2),
        Xor { dst, a, b } => ([2, dst, a, b, 0, 0, 0, 0, 0, 0], 1, 2),
        Not { dst, a } => ([3, dst, a, 0, 0, 0, 0, 0, 0, 0], 1, 1),
        Maj3 { dst, a, b, c } => ([4, dst, a, b, c, 0, 0, 0, 0, 0], 1, 3),
        PopCount { .. } => unreachable!("lowered before scheduling"),
        SkipAdd {
            dst_lo,
            dst_hi,
            inputs: [a, b, c, d, e, f, g],
        } => ([5, dst_lo, dst_hi, a, b, c, d, e, f, g], 2, 7),
    }
}

pub fn windows(t: &TableSpec) -> Vec<u32> {
    let mut data = Vec::new();
    use spliff_core::srel::{POPCOUNT_SCRATCH, POPCOUNT_WINDOW};
    let mut slots = vec![usize::MAX; t.num_wires as usize + POPCOUNT_SCRATCH];
    let schedule = t.lower_popcounts().expect("validated trace");
    let mut ops = schedule.iter().peekable();
    while ops.peek().is_some() {
        let mut wires = Vec::new();
        let mut loads = Vec::new();
        let mut levels: Vec<Vec<[u32; 10]>> = Vec::new();
        let mut written = vec![0; SLOTS];
        let mut read = vec![0; SLOTS];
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
            if levels.len() == depth {
                levels.push(Vec::new());
            }
            levels[depth].push(code);
        }
        let stores = wires
            .iter()
            .enumerate()
            .filter(|(i, w)| written[*i] != 0 && **w < t.num_wires)
            .map(|(i, &w)| [i as u32, w])
            .collect::<Vec<_>>();
        data.extend([loads.len() as u32, levels.len() as u32, stores.len() as u32]);
        data.extend(loads.into_iter().flatten());
        for level in levels {
            data.push(level.len() as u32);
            data.extend(level.into_iter().flatten());
        }
        data.extend(stores.into_iter().flatten());
        for w in wires {
            slots[w as usize] = usize::MAX;
        }
    }
    assert!(u32::try_from(data.len()).is_ok());
    data
}

// After five lane exchanges the register number supplies frequency bits
// 0, 1 and 7. Reorder the key once, and undo the permutation at reduction.
pub fn key(key: &[[u32; 2]]) -> Vec<u32> {
    // Reversing the frequency cancels the reversal of the low five
    // lane bits. The remaining three bits select a block of 32 pairs.
    const BLOCKS: [usize; 8] = [0, 128, 64, 192, 1, 129, 65, 193];
    let mut packed = Vec::with_capacity(key.len() * 2);
    for row in key.chunks_exact(256) {
        for base in BLOCKS {
            for lane in 0..32 {
                packed.extend(row[base + 2 * lane]);
            }
        }
    }
    packed
}

/// Pin the entire canonical descriptor. Alternate schedules, changed
/// public ties or changed product ordering must use the generic evaluator.
pub fn compiled(t: &TableSpec) -> u32 {
    let (name, kind, expected) = match t.num_wires {
        64260 => (
            "sha256",
            1,
            [
                139, 12, 95, 89, 185, 78, 180, 133, 251, 102, 177, 93, 57, 245, 120, 164, 254, 231,
                127, 186, 104, 211, 123, 16, 209, 81, 172, 206, 158, 15, 124, 25,
            ],
        ),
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
