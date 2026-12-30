//! Layout of the cross-field opening. Each public weight corresponds to
//! 3, 5 or 10 base-85 digits packed in groups of 64 weights. In the first
//! sumcheck we place their planes in different columns at the same row.
//! This is just a permutation. Every commitment, including its blinds,
//! still uses its original matrix in the original coefficient order.
// The native code only needs the permutation. The Wasm verifier
// contracts the corresponding rectangles at the first sumcheck point.
#![cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
use crate::ntt::C;

pub const BLIND: usize = 23;
pub const STRIDE: usize = 10 * C / 64 + BLIND;
pub const LIMBS: usize = 10;
pub const QUOTIENT: usize = 14;
pub const WIDTH: usize = LIMBS + QUOTIENT - 1;
pub const AUX: usize = (3 * (QUOTIENT + 5 * (WIDTH - 1))).div_ceil(64);
const COLS: usize = 32;
const PAD: usize = 5;

pub struct Tile {
    pub first: usize,
    pub row: usize,
    pub rows: usize,
    pub columns: Vec<usize>,
    pub plane: usize,
}

pub struct Layout {
    pub order: Vec<u32>,
    pub tiles: Vec<Tile>,
}

impl Layout {
    pub fn new(count: usize, len: usize, folded: usize) -> Self {
        let prefix = len - 2 * folded;
        let data = count * STRIDE + (3 * prefix + 5 * folded) / 64 + BLIND;
        let h = (data + AUX + PAD).div_ceil(COLS);
        let mut order = vec![u32::MAX; data];
        let mut free = vec![true; data];
        let mut tiles = vec![];
        let mut used = [0; COLS];
        let mut remaining = vec![];
        let deferred = count * C;
        for (begin, size, width) in [
            (0, deferred, 10),
            (deferred + prefix, folded, 5),
            (deferred, prefix, 3),
        ] {
            assert_eq!((begin | size) % 64, 0);
            let ring = |i: usize, plane: usize| {
                if width == 10 {
                    i / C * STRIDE + (i % C / 64) * width + plane
                } else {
                    count * STRIDE + (begin - deferred) / 64 * 3 + (i - begin) / 64 * width + plane
                }
            };
            let mut first = begin;
            while first < begin + size {
                let mut cols: [usize; COLS] = std::array::from_fn(|i| i);
                cols.sort_unstable_by_key(|&j| (used[j], j));
                let columns = cols[..width].to_vec();
                let row = used[columns[width - 1]];
                let limit = columns
                    .iter()
                    .map(|&c| h.min(data.saturating_sub(c * h)))
                    .min()
                    .unwrap();
                let rows = limit.saturating_sub(row).min((begin + size - first) / 64);
                if rows == 0 {
                    for k in 0..width {
                        remaining.push((first, begin + size, k, ring(first, k), width));
                    }
                    break;
                }
                for (k, &col) in columns.iter().enumerate() {
                    used[col] = row + rows;
                    for j in 0..rows {
                        let pos = col * h + row + j;
                        order[ring(first + 64 * j, k)] = pos as u32;
                        free[pos] = false;
                    }
                }
                tiles.push(Tile {
                    first,
                    row,
                    rows,
                    columns,
                    plane: 0,
                });
                first += rows * 64;
            }
        }
        // The last incomplete rectangle can use separate strips. Blinds
        // fill the holes left by the rectangles and have zero lift weight.
        let mut holes = free
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .peekable();
        for (mut first, end, plane, mut index, stride) in remaining {
            while first < end {
                let pos = *holes.peek().unwrap();
                let mut rows = 0;
                while first + 64 * rows < end
                    && pos % h + rows < h
                    && holes.peek() == Some(&(pos + rows))
                {
                    order[index] = holes.next().unwrap() as u32;
                    rows += 1;
                    index += stride;
                    if stride == 10 && (first + rows * 64) % C == 0 {
                        index += BLIND;
                    }
                }
                tiles.push(Tile {
                    first,
                    row: pos % h,
                    rows,
                    columns: vec![pos / h],
                    plane,
                });
                first += 64 * rows;
            }
        }
        for v in &mut order {
            if *v == u32::MAX {
                *v = holes.next().unwrap() as u32;
            }
        }
        assert!(holes.next().is_none());
        Self { order, tiles }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub unsafe extern "C" fn spark_lift_order(
    count: usize,
    len: usize,
    folded: usize,
    dest: *mut u32,
    n: usize,
) {
    let layout = Layout::new(count, len, folded);
    assert_eq!(layout.order.len(), n);
    std::ptr::copy_nonoverlapping(layout.order.as_ptr(), dest, n);
}

#[test]
fn permutation_and_tiles() {
    for (count, len, folded) in [
        (9, 234496, 70656),
        (9, 224256, 70656),
        (7, 112640, 37888),
        (9, 203776, 37888),
    ] {
        let layout = Layout::new(count, len, folded);
        let h = (layout.order.len() + AUX + PAD).div_ceil(COLS);
        let mut sorted = layout.order.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().enumerate().all(|(i, &v)| i as u32 == v));
        let mut covered = vec![false; sorted.len()];
        for tile in layout.tiles {
            for j in 0..tile.rows {
                let i = tile.first + 64 * j;
                let prefix = len - 2 * folded;
                let at = if i < count * C {
                    i / C * STRIDE + (i % C) / 64 * 10
                } else {
                    let off = i - count * C;
                    count * STRIDE + 3 * off.min(prefix) / 64 + 5 * off.saturating_sub(prefix) / 64
                };
                for (k, col) in tile.columns.iter().enumerate() {
                    let r = at + tile.plane + k;
                    assert!(!std::mem::replace(&mut covered[r], true));
                    assert_eq!(layout.order[r] as usize, col * h + tile.row + j);
                }
            }
        }
        assert_eq!(covered.iter().filter(|&&v| !v).count(), (count + 1) * BLIND);
    }
}
