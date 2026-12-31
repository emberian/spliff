//! In-row node hashes. A SHA message starts after the seeded CV. BLAKE3
//! uses a fixed IV and puts the seed in the first four message words.
use super::*;

pub(super) const WOTS_ROWS: usize = 7 * 35 * 5;
pub(super) const WOTS_KEY: u32 = 130;
pub(super) const WOTS_ADDR: u32 = WOTS_KEY + 256;
pub(super) const WOTS_TAG: u32 = WOTS_ADDR + 54 + 9;
pub(super) const WOTS_ACTIVE: u32 = WOTS_TAG + 21;
pub(super) const WOTS_OUT: u32 = WOTS_ACTIVE + 3;
pub(super) const STEP_KEY: u32 = VALUE + 130;

pub(super) fn key_bits(sha: bool) -> u32 {
    if sha {
        256
    } else {
        128
    }
}

// A bilinear gate requires Boolean factors, so b-a cannot be a factor.
// Instead check p = s*a and z-a+p = s*b. The second equality selects
// a when s=0 and b when s=1, including the case (a,b)=(1,0).
pub(super) fn choose(t: &mut TableSpec, a: u32, b: u32, s: u32, z: u32, mask: u32, compute: bool) {
    for i in 0..128 {
        let (a, b, z, p) = (a + i, b + i, z + i, mask + i);
        if compute {
            // Doubling the inputs yields s XOR a and s AND a together.
            // If a and b differ, the third vote selects the child.
            t.forward_schedule.extend([
                BitSliceOp::SkipAdd {
                    dst_lo: z,
                    dst_hi: p,
                    inputs: [s, s, a, a, 0, 0, 0],
                },
                BitSliceOp::Maj3 { dst: z, a, b, c: z },
            ]);
        } else {
            // An interior child is already the preceding digest.
            t.forward_schedule.push(BitSliceOp::And { dst: p, a, b: s });
        }
        t.constraints.push(SparseRow::bilinear_product(
            vec![(p, 1)],
            vec![(s, 1)],
            vec![(a, 1)],
        ));
        t.constraints.push(SparseRow::bilinear_product(
            vec![(z, 1), (a, -1), (p, 1)],
            vec![(s, 1)],
            vec![(b, 1)],
        ));
    }
}

#[cfg(test)]
pub(super) fn selector_table(name: &str) -> TableSpec {
    let mut t = table(name, 257);
    t.num_wires += 2 * 128;
    choose(&mut t, 2, 130, 258, 259, 259 + 128, true);
    t
}

// The first 256 entries are the CV. Byte offsets below are relative to
// the message. SHA reverses the four bytes within each compression word.
struct BlockWires {
    wires: [u32; 768],
    flip: usize,
}

impl BlockWires {
    fn new(sha: bool, key: u32, bytes: usize) -> Self {
        let mut block = Self {
            wires: [0; 768],
            flip: if sha { 24 } else { 0 },
        };
        if sha {
            for i in 0..256 {
                block.wires[i] = key + i as u32;
            }
            block.put(bytes * 8 + 7, 1);
            for i in 0..32 {
                block.wires[736 + i] = (((64 + bytes) * 8 >> i) & 1) as u32;
            }
        } else {
            assert_eq!(bytes, 64);
            for i in 0..256 {
                block.wires[i] = IV[i / 32] >> (i % 32) & 1;
            }
            block.node(0, key, 128);
        }
        block
    }

    fn put(&mut self, bit: usize, wire: u32) {
        self.wires[256 + (bit ^ self.flip)] = wire;
    }

    fn be(&mut self, last: usize, base: u32, n: usize) {
        for i in 0..n {
            self.put(8 * (last - i / 8) + i % 8, base + i as u32);
        }
    }

    fn node(&mut self, byte: usize, base: u32, n: usize) {
        for i in 0..n {
            self.put(8 * byte + (i ^ self.flip), base + i as u32);
        }
    }

    fn lean(sha: bool, key: u32, pos: u32, shift: usize, layer: u32) -> Self {
        let mut b = Self::new(sha, key, if sha { 48 } else { 64 });
        let offset = if sha { 0 } else { 128 };
        for i in shift..32 {
            b.put(offset + i - shift, pos + i as u32);
        }
        b.put(offset + 55, layer);
        b.put(offset + 56, 1);
        b
    }

    fn slh(key: u32, addr: u32, tag: u32, bytes: usize) -> Self {
        let mut b = Self::new(true, key, bytes);
        b.be(0, tag, 3);
        b.be(8, addr, 54);
        b.be(13, addr + 54, 9);
        b
    }
}

// One private leanXMSS clock tick. The same chain and stage bits enter
// both the live Hotwire state and the compression's domain separation.
pub(super) fn lean_step(t: TableSpec, sha: bool) -> (TableSpec, u32) {
    let index = STEP_KEY + key_bits(sha);
    let mut b = BlockWires::lean(sha, STEP_KEY, index, 0, GROUP);
    let offset = if sha { 0 } else { 128 };
    b.put(offset + 61, STAGE);
    b.put(offset + 62, STAGE + 1);
    b.node((offset + 128) / 8, VALUE, 128);
    for i in 0..6 {
        b.put(offset + 256 + i, CHAIN + i as u32);
    }
    let scratch = t.num_wires;
    let mut nodes = hashes::TreeNodes::new(t, sha);
    // BLAKE3 feed-forward reads only a and c. Its final d bank can
    // hold the digest. SHA consumes the shared sum at scratch[8..40]
    // low bit first, so each result bit can replace its own input.
    // Keep scratch[0..8] live for the remaining feed-forward carries.
    let end = nodes.table().num_wires;
    let output = if sha { scratch + 8 } else { end - 128 };
    nodes.table().num_wires = output + 128;
    nodes.compress(&b.wires, output);
    let (t, base) = nodes.finish_with_outputs(end - output);
    assert_eq!(base, output);
    (t, output)
}

// Place the last selection masks immediately before and over the
// compression scratch. They are written only after its final use.
fn with_masks(mut t: TableSpec, sha: bool, bits: u32) -> (hashes::TreeNodes, u32, u32) {
    let base = t.num_wires;
    let reuse = if sha { 73 } else { bits };
    t.num_wires += bits - reuse;
    let mut nodes = hashes::TreeNodes::new(t, sha);
    let masks = nodes.table().num_wires - bits;
    assert!(masks >= base);
    (nodes, masks, reuse)
}

pub(super) fn wots_tag(layer: usize, chain: usize, first: usize) -> u64 {
    (layer | chain << 3 | first << 9 | (first + 1) << 13 | (first + 2) << 17) as u64
}

pub(super) fn wots_table() -> TableSpec {
    let mut t = table("slh_wots_3", WOTS_OUT - 2);
    t.num_wires += 128;
    let (mut nodes, last_mask, reuse) = with_masks(t, true, 128);
    let mut a = 2;
    for j in 0..3 {
        let mut b = BlockWires::slh(WOTS_KEY, WOTS_ADDR, WOTS_TAG, 38);
        b.be(17, WOTS_TAG + 3, 6);
        b.be(21, WOTS_TAG + 9 + 4 * j, 4);
        b.node(22, a, 128);
        let hash = nodes.reserve_node();
        nodes.compress(&b.wires, hash);
        let next = if j == 2 {
            WOTS_OUT
        } else {
            nodes.reserve_node()
        };
        // Folding both SHA message sigmas of the two fixed final words
        // frees at least 4*32 carry wires in each compression.
        let mask = if j == 2 {
            last_mask
        } else {
            nodes.reserve_node()
        };
        choose(nodes.table(), a, hash, WOTS_ACTIVE + j, next, mask, true);
        a = next;
    }
    nodes.finish_with_outputs(reuse).0
}

#[derive(Clone, Copy)]
pub(super) struct PathLayout {
    pub slh: bool,
    pub sha: bool,
    pub levels: usize,
    pub key: u32,
    pub pos: u32,
    pub addr: u32,
    pub tag: u32,
    pub child: u32,
}

impl PathLayout {
    pub fn new(slh: bool, sha: bool) -> Self {
        let levels = if slh { 3 } else { 2 };
        let key = 2 + 256 * levels as u32;
        let pos = key + key_bits(sha);
        let addr = pos + if slh { 16 } else { 32 };
        let tag = addr + if slh { 63 } else { 0 };
        let child = tag + if slh { 16 } else { 11 };
        Self {
            slh,
            sha,
            levels,
            key,
            pos,
            addr,
            tag,
            child,
        }
    }

    pub fn code(self, layer: usize, fors: bool, height: usize) -> u64 {
        let tag = if self.slh {
            layer | (fors as usize) << 3 | height << 4 | (height + 1) << 8 | (height + 2) << 12
        } else {
            layer | height << 1 | (height + 1) << 6
        };
        tag as u64
    }

    pub fn table(self) -> TableSpec {
        let mut t = table("merkle_path", self.child - 2);
        t.num_wires += 256;
        let (mut nodes, masks, reuse) = with_masks(t, self.sha, 128 * self.levels as u32);
        let mut children = vec![self.child];
        for j in 0..self.levels {
            let pair = 2 + 256 * j as u32;
            let shift = j + 1;
            let b = if self.slh {
                let mut b = BlockWires::slh(self.key, self.addr, self.tag, 54);
                b.put(72, self.tag + 3);
                b.put(73, 1);
                b.be(17, self.tag + 4 + 4 * j as u32, 4);
                b.be(21, self.pos + shift as u32, 16 - shift);
                b.node(22, pair, 256);
                b
            } else {
                let mut b = BlockWires::lean(self.sha, self.key, self.pos, shift, self.tag);
                let offset = if self.sha { 0 } else { 128 };
                b.put(offset + 57, 1);
                for i in 0..5 {
                    b.put(offset + 32 + i, self.tag + 1 + (5 * j + i) as u32);
                }
                b.node((offset + 128) / 8, pair, 256);
                b
            };
            let parent = if shift == self.levels {
                self.child + 128
            } else {
                let digest = nodes.reserve_node();
                children.push(digest);
                digest
            };
            nodes.compress(&b.wires, parent);
        }
        // Hashing reads the ordered pairs directly. Delay selection until
        // BLAKE3's 256 scratch bits are free. SHA saves the same space
        // per node in its constant message schedule as in WOTS.
        let mut t = nodes.finish_with_outputs(reuse).0;
        for (j, child) in children.into_iter().enumerate() {
            let j = j as u32;
            let pair = 2 + 256 * j;
            choose(
                &mut t,
                pair,
                pair + 128,
                self.pos + j,
                child,
                masks + 128 * j,
                j == 0,
            );
        }
        t
    }
}

#[test]
fn mux_truth_table() {
    let t = selector_table("mux");
    // Cycle through (a,b) = 00, 10, 01, 11 in each node.
    let mut hints = vec![false; 257];
    for i in 0..128 {
        hints[i] = i & 1 != 0;
        hints[i + 128] = i & 2 != 0;
    }
    for s in [false, true] {
        hints[256] = s;
        let mut row = t.checked_row(&[], &hints).unwrap();
        let start = usize::from(s) * 128;
        assert_eq!(row[259..387], hints[start..start + 128]);
        // Reject either a forged output or a coordinated mask change.
        for i in 0..4 {
            row[259 + i] ^= true;
            assert!(!t.check_assignment(&row));
            row[387 + i] ^= true;
            assert!(!t.check_assignment(&row));
            row[259 + i] ^= true;
            assert!(!t.check_assignment(&row));
            row[387 + i] ^= true;
        }
    }
}
