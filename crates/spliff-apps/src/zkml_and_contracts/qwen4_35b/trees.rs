//! BLAKE3 tree wiring for private checkpoint bytes. Each compression
//! uses the existing variable-counter table. Only the shape of the tree
//! and the domain constants enter the relation.
use super::*;
use crate::hashes::{self, Block, Hash, IV};
use spliff_core::srel::{
    Port as P,
    WireLink::{self, Copy, Pin},
};

// Dynamic BLAKE3 layout in hashes::compressions.
const OUT: u32 = 2;
const CV: u32 = 258;
const MSG: u32 = CV + 256;
const LEN: u32 = MSG + 512;
const COUNTER: u32 = LEN + 64;
const START: u32 = 1;
const END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;

#[derive(Default)]
pub(super) struct Trees {
    blocks: Vec<Block>,
    // Key reconstruction needs the row numbers and pins only.
    shape_rows: Option<u32>,
    pub links: Vec<WireLink>,
}

pub(super) struct Span {
    first: u32,
    pub(super) bytes: usize,
    pub root: P,
}

impl Span {
    // All leaf blocks are emitted before the parent nodes.
    fn visit(&self, mut offset: usize, len: usize, mut f: impl FnMut(P, usize, usize)) {
        assert!(offset + len <= self.bytes);
        let mut done = 0;
        while done < len {
            let n = (len - done).min(64 - offset % 64);
            f(
                P(
                    0,
                    self.first + (offset / 64) as u32,
                    MSG + (offset % 64) as u32 * 8,
                ),
                done,
                n,
            );
            offset += n;
            done += n;
        }
    }

    pub fn bind(&self, links: &mut Vec<WireLink>, offset: usize, p: P, bytes: usize) {
        self.visit(offset, bytes, |dest, i, n| {
            links.push(Copy(dest, P(p.0, p.1, p.2 + 8 * i as u32), 8 * n as u16));
        });
    }

    pub fn pin(&self, links: &mut Vec<WireLink>, offset: usize, bytes: &[u8]) {
        self.visit(offset, bytes.len(), |dest, i, n| {
            for (j, chunk) in bytes[i..i + n].chunks(8).enumerate() {
                let mut word = [0; 8];
                word[..chunk.len()].copy_from_slice(chunk);
                links.push(Pin(
                    P(0, dest.1, dest.2 + 64 * j as u32),
                    8 * chunk.len() as u8,
                    u64::from_le_bytes(word),
                ));
            }
        });
    }
}

impl Trees {
    pub fn new(key_only: bool) -> Self {
        Self {
            shape_rows: key_only.then_some(0),
            ..Self::default()
        }
    }

    fn next_row(&self) -> u32 {
        self.shape_rows.unwrap_or_else(|| u32::try_from(self.blocks.len()).expect("tree rows"))
    }

    fn push(&mut self, b: Block, previous: Option<u32>) -> u32 {
        let r = self.next_row();
        if let Some(prev) = previous {
            self.links.push(Copy(P(0, prev, OUT), P(0, r, CV), 256));
        } else {
            // Only public IVs or a context-derived IV can reach this case.
            for (j, pair) in b.cv.chunks_exact(2).enumerate() {
                let v = u64::from(pair[0]) | u64::from(pair[1]) << 32;
                self.links.push(Pin(P(0, r, CV + j as u32 * 64), 64, v));
            }
        }
        let format = u64::from(b.len) | u64::from(b.flags) << 32;
        self.links.push(Pin(P(0, r, LEN), 64, format));
        self.links.push(Pin(P(0, r, COUNTER), 64, b.counter));
        for i in (b.len..64).step_by(8) {
            self.links
                .push(Pin(P(0, r, MSG + i * 8), (64 - i).min(8) as u8 * 8, 0));
        }
        if let Some(count) = &mut self.shape_rows {
            *count = count.checked_add(1).expect("tree rows");
        } else {
            self.blocks.push(b);
        }
        r
    }

    pub fn derived(&mut self, material: &[u8], context: &[u8]) -> Span {
        // BLAKE3 DERIVE_KEY_CONTEXT, followed by DERIVE_KEY_MATERIAL.
        let iv = Block::new(IV, context, 32 | START | END | ROOT).blake();
        self.tree(material.len(), material.chunks(1024), iv, 64)
    }

    pub fn hash(&mut self, bytes: &[u8]) -> Span {
        self.tree(bytes.len(), bytes.chunks(1024), IV, 0)
    }

    // Reuse a single chunk for shape-only trees. No weight or score
    // bytes enter the verification key, including the partial final block.
    pub fn hash_shape(&mut self, len: usize) -> Span {
        assert!(self.shape_rows.is_some());
        const CHUNK: [u8; 1024] = [0; 1024];
        let chunks = (0..len).step_by(1024).map(|i| &CHUNK[..(len - i).min(1024)]);
        self.tree(len, chunks, IV, 0)
    }

    fn tree<'a>(
        &mut self,
        len: usize,
        chunks: impl Iterator<Item = &'a [u8]>,
        iv: [u32; 8],
        mode: u32,
    ) -> Span {
        assert!(len > 0);
        let first = self.next_row();
        let mut level = Vec::with_capacity(len.div_ceil(1024));
        for (counter, chunk) in chunks.enumerate() {
            let mut cv = iv;
            let mut previous = None;
            for (i, part) in chunk.chunks(64).enumerate() {
                let mut flags = mode;
                if i == 0 {
                    flags |= START;
                }
                if (i + 1) * 64 >= chunk.len() {
                    flags |= END;
                    if len <= 1024 {
                        flags |= ROOT;
                    }
                }
                let mut b = Block::new(cv, part, flags);
                b.counter = counter as u64;
                if self.shape_rows.is_none() {
                    cv = b.blake();
                }
                previous = Some(self.push(b, previous));
            }
            level.push((previous.unwrap(), cv));
        }
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            for pair in level.chunks(2) {
                if pair.len() == 1 {
                    next.push(pair[0]);
                    continue;
                }
                let flags = mode | PARENT | if level.len() == 2 { ROOT } else { 0 };
                let mut b = Block::new(iv, &[0; 64], flags);
                b.words[..8].copy_from_slice(&pair[0].1);
                b.words[8..].copy_from_slice(&pair[1].1);
                let r = self.push(b, None);
                for (j, &(child, _)) in pair.iter().enumerate() {
                    self.links
                        .push(Copy(P(0, child, OUT), P(0, r, MSG + j as u32 * 256), 256));
                }
                next.push((r, if self.shape_rows.is_none() { b.blake() } else { iv }));
            }
            level = next;
        }
        Span {
            first,
            bytes: len,
            root: P(0, level[0].0, OUT),
        }
    }

    pub fn install(&mut self, w: &mut Witness) -> Result<()> {
        assert!(w.srel.tables.is_empty());
        // Every workload includes a multi-chunk tree, hence the counter ABI.
        if let Some(rows) = self.shape_rows {
            // Preserve the application row-count trailer. This temporary
            // stream is discarded when extracting the public key.
            w.table(hashes::blake3_tree_spec(), rows as usize, |_, _| {
                unreachable!("key reconstruction has no compression witness")
            });
        } else {
            hashes::compressions(w, Hash::Blake3, std::mem::take(&mut self.blocks))?;
        }
        assert_eq!(w.srel.tables[0].num_hints, 896);
        Ok(())
    }

    pub fn finish(self, w: &mut Witness, roots: Vec<u8>) {
        let count = roots.len() / 32;
        let bits = count.next_power_of_two().ilog2().max(1) as u8;
        let mut t = contracts::public_table("public_digests", 256, 2 * u32::from(bits));
        let ptr = pointer(&mut t, 258, bits);
        let id = w.output_table(t, count, Some(roots), 1, move |i, r| {
            r.pointer(i as u64, bits)
        });
        let mut hw = HotwireLinkSpec {
            regions: vec![(id, ptr, vec![], vec![])],
            bindings: self.links,
            virtual_reads: vec![],
        };
        hw.coalesce_bindings();
        w.srel.hotwire = Some(hw);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_and_domain() {
        for size in [1, 64, 428, 1024, 1025, 8192, 9728, 524288] {
            let data = (0..size).map(|i| (i * 7) as u8).collect::<Vec<_>>();
            let mut trees = Trees::default();
            let span = trees.hash(&data);
            let got = |b: Block| b.blake().map(u32::to_le_bytes).as_flattened().to_vec();
            assert_eq!(
                got(trees.blocks[span.root.1 as usize]),
                blake3::hash(&data).as_bytes()
            );
            let span = trees.derived(&data, b"Q4/expert/v1");
            assert_eq!(
                got(trees.blocks[span.root.1 as usize]),
                blake3::derive_key("Q4/expert/v1", &data)
            );
            let mut shape = Trees::new(true);
            shape.hash_shape(data.len());
            let other = shape.derived(&data, b"Q4/expert/v1");
            assert_eq!(span.root, other.root);
            assert_eq!(trees.links, shape.links);
            assert_eq!(trees.next_row(), shape.next_row());
        }
    }
}
