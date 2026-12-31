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
    pub(super) archived: bool,
    // Key reconstruction needs the row numbers and pins only.
    shape_rows: Option<u32>,
    pub links: Vec<WireLink>,
}

pub(super) struct Span {
    first: u32,
    pub(super) bytes: usize,
    pub root: P,
}

pub(super) fn pin_rows(
    links: &mut Vec<WireLink>,
    p: P,
    bits: u8,
    value: u64,
    rows: usize,
    step: u32,
) {
    for (start, count) in stride_runs(rows) {
        let at = P(p.0, p.1 + start * step, p.2);
        links.push(if count == 1 {
            Pin(at, bits, value)
        } else {
            WireLink::PinStride(at, bits, value, count, step)
        });
    }
}

impl Span {
    // Copy a fixed field from successive aligned BLAKE3 blocks.
    pub fn bind_rows(
        &self,
        links: &mut Vec<WireLink>,
        offset: usize,
        dst: P,
        bytes: usize,
        rows: usize,
        src_step: u32,
        dst_step: u32,
    ) {
        assert!(rows > 0 && offset % 64 + bytes <= 64);
        assert!(offset + (rows - 1) * src_step as usize * 64 + bytes <= self.bytes);
        for (start, count) in stride_runs(rows) {
            let a = P(
                0,
                self.first + (offset / 64) as u32 + start * src_step,
                MSG + (offset % 64) as u32 * 8,
            );
            let b = P(dst.0, dst.1 + start * dst_step, dst.2);
            let bits = (bytes * 8) as u16;
            links.push(if count == 1 {
                Copy(a, b, bits)
            } else {
                WireLink::CopyStride(a, b, bits, count, src_step, dst_step)
            });
        }
    }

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
        self.shape_rows
            .unwrap_or_else(|| u32::try_from(self.blocks.len()).expect("tree rows"))
    }

    pub fn derived(&mut self, material: &[u8], context: &[u8]) -> Span {
        let iv = Block::new(IV, context, 32 | START | END | ROOT).blake();
        self.tree(material.len(), material, iv, 64)
    }

    pub fn hash(&mut self, bytes: &[u8]) -> Span {
        self.tree(bytes.len(), bytes, IV, 0)
    }

    pub fn hash_shape(&mut self, len: usize) -> Span {
        assert!(self.shape_rows.is_some());
        self.tree(len, &[], IV, 0)
    }

    fn pin_iv(&mut self, iv: [u32; 8], first: u32, n: usize, step: u32) {
        for (j, &[lo, hi]) in iv.as_chunks::<2>().0.iter().enumerate() {
            pin_rows(
                &mut self.links,
                P(0, first, CV + 64 * j as u32),
                64,
                u64::from(lo) | u64::from(hi) << 32,
                n,
                step,
            );
        }
    }

    fn tree(&mut self, len: usize, data: &[u8], iv: [u32; 8], mode: u32) -> Span {
        use rayon::prelude::*;
        assert!(len > 0);
        let first = self.next_row();
        let chunks = len.div_ceil(1024);
        let leaves = len.div_ceil(64);
        let total = leaves + chunks - 1;
        let end = first
            .checked_add(total.try_into().expect("tree size"))
            .expect("tree rows");
        let flags = |i: usize, last: bool| {
            mode | if i == 0 { START } else { 0 }
                | if last {
                    END | if chunks == 1 { ROOT } else { 0 }
                } else {
                    0
                }
        };
        let mut level = vec![(0u32, iv); chunks];
        if let Some(count) = &mut self.shape_rows {
            *count = end;
        } else {
            assert_eq!(len, data.len());
            self.blocks.reserve(total);
            self.blocks
                .resize(first as usize + leaves, Block::new(iv, &[], 0));
            let fill =
                |(counter, (blocks, node)): (usize, (&mut [Block], &mut (u32, [u32; 8])))| {
                    let mut cv = iv;
                    let bytes = &data[1024 * counter..];
                    let last = blocks.len() - 1;
                    for (i, (dst, part)) in blocks.iter_mut().zip(bytes.chunks(64)).enumerate() {
                        *dst = Block::new(cv, part, flags(i, i == last));
                        dst.counter = counter as u64;
                        cv = dst.blake();
                    }
                    node.1 = cv;
                };
            let dst = &mut self.blocks[first as usize..];
            if chunks >= 32 {
                dst.par_chunks_mut(16)
                    .zip_eq(level.par_iter_mut())
                    .enumerate()
                    .with_min_len(4)
                    .for_each(fill);
            } else {
                dst.chunks_mut(16)
                    .zip(&mut level)
                    .enumerate()
                    .for_each(fill);
            }
        }
        // Chunk addresses are independent of worker order. Only public
        // dimensions, flags and IVs participate in fixed bindings.
        self.links.reserve(if self.archived {
            3 * leaves + 11 * chunks
        } else {
            chunks + 48 + 12 * chunks.ilog2() as usize
        });
        if !self.archived {
            self.pin_iv(iv, first, chunks, 16);
            // All but the final chunk have the same lengths and flags.
            // The final chunk may have a short block or the root flag.
            if chunks >= 8 {
                self.full_chunks(first, chunks - 1, mode, false);
            }
        }
        for (c, node) in level.iter_mut().enumerate() {
            let row = first + (16 * c) as u32;
            let n = (leaves - 16 * c).min(16);
            let last = row + n as u32 - 1;
            node.0 = last;
            let bytes = (len - (16 * c + n - 1) * 64).min(64);
            let format = |i| {
                (if i + 1 == n { bytes } else { 64 }) as u64
                    | (u64::from(flags(i, i + 1 == n)) << 32)
            };
            if self.archived {
                self.pin_iv(iv, row, 1, 1);
                for i in 0..n {
                    let r = row + i as u32;
                    if i != 0 {
                        self.links.push(Copy(P(0, r - 1, OUT), P(0, r, CV), 256));
                    }
                    self.links.push(Pin(P(0, r, LEN), 64, format(i)));
                    self.links.push(Pin(P(0, r, COUNTER), 64, c as u64));
                }
            } else {
                pin_rows(&mut self.links, P(0, row, COUNTER), 64, c as u64, n, 1);
                if chunks >= 8 && c + 1 < chunks {
                    continue;
                }
                copy_rows(
                    &mut self.links,
                    P(0, row, OUT),
                    P(0, row + 1, CV),
                    256,
                    n - 1,
                    1,
                );
                self.links.push(Pin(P(0, row, LEN), 64, format(0)));
                if n > 1 {
                    pin_rows(&mut self.links, P(0, row + 1, LEN), 64, format(1), n - 2, 1);
                    self.links.push(Pin(P(0, last, LEN), 64, format(n - 1)));
                }
            }
            for i in (bytes..64).step_by(8) {
                self.links.push(Pin(
                    P(0, last, MSG + i as u32 * 8),
                    (64 - i).min(8) as u8 * 8,
                    0,
                ));
            }
        }
        // Reduce in place, carrying the unpaired right subtree unchanged.
        let mut row = first + leaves as u32;
        while level.len() > 1 {
            let parents = level.len() / 2;
            let flags = mode | PARENT | if level.len() == 2 { ROOT } else { 0 };
            let format = 64 | u64::from(flags) << 32;
            if !self.archived {
                self.pin_iv(iv, row, parents, 1);
                pin_rows(&mut self.links, P(0, row, LEN), 64, format, parents, 1);
                pin_rows(&mut self.links, P(0, row, COUNTER), 64, 0, parents, 1);
            }
            // The last pair can contain an unpaired subtree carried
            // from another level. All earlier pairs have uniform stride.
            let run = if !self.archived && parents > 2 {
                parents - 1
            } else {
                0
            };
            if run > 0 {
                let step = level[2].0 - level[0].0;
                for j in 0..2 {
                    for (start, count) in stride_runs(run) {
                        let a = P(0, level[2 * start as usize + j].0, OUT);
                        let b = P(0, row + start, MSG + 256 * j as u32);
                        self.links
                            .push(WireLink::CopyStride(a, b, 256, count, step, 1));
                    }
                }
            }
            for i in 0..parents {
                let (left, right) = (level[2 * i], level[2 * i + 1]);
                if self.archived {
                    self.pin_iv(iv, row, 1, 1);
                    self.links.push(Pin(P(0, row, LEN), 64, format));
                    self.links.push(Pin(P(0, row, COUNTER), 64, 0));
                }
                if i >= run {
                    self.links
                        .push(Copy(P(0, left.0, OUT), P(0, row, MSG), 256));
                    self.links
                        .push(Copy(P(0, right.0, OUT), P(0, row, MSG + 256), 256));
                }
                let cv = if self.shape_rows.is_none() {
                    let mut b = Block::new(iv, &[0; 64], flags);
                    b.words[..8].copy_from_slice(&left.1);
                    b.words[8..].copy_from_slice(&right.1);
                    self.blocks.push(b);
                    b.blake()
                } else {
                    iv
                };
                level[i] = (row, cv);
                row += 1;
            }
            if level.len() % 2 != 0 {
                level[parents] = level[2 * parents];
            }
            level.truncate(level.len().div_ceil(2));
        }
        debug_assert_eq!(row, end);
        Span {
            first,
            bytes: len,
            root: P(0, level[0].0, OUT),
        }
    }

    fn full_chunks(&mut self, first: u32, n: usize, mode: u32, root: bool) {
        for i in 0..16 {
            let r = first + i;
            if i != 0 {
                copy_rows(&mut self.links, P(0, r - 1, OUT), P(0, r, CV), 256, n, 16);
            }
            let flags = mode
                | match i {
                    0 => START,
                    15 if root => END | ROOT,
                    15 => END,
                    _ => 0,
                };
            pin_rows(
                &mut self.links,
                P(0, r, LEN),
                64,
                64 | u64::from(flags) << 32,
                n,
                16,
            );
        }
    }

    // Each probability vector is exactly one full BLAKE3 chunk. Emit the
    // same 16-block chain for every token, with a fresh counter of zero.
    pub fn probabilities(&mut self, rows: &[router::Decision], public: u16, roots: &mut Vec<u8>) {
        use rayon::prelude::*;
        let first = self.next_row();
        let n = rows.len();
        assert!((1..=LAYERS * 64).contains(&n));
        roots.resize(n * 32, 0);
        let flags = |i| match i {
            0 => START,
            15 => END | ROOT,
            _ => 0,
        };
        if let Some(count) = &mut self.shape_rows {
            *count += (16 * n) as u32;
        } else {
            self.blocks
                .resize(first as usize + 16 * n, Block::new(IV, &[], 0));
            self.blocks[first as usize..]
                .par_chunks_exact_mut(16)
                .zip_eq(rows.par_iter())
                .zip_eq(roots.par_chunks_exact_mut(32))
                .with_min_len(8)
                .for_each(|((blocks, decision), digest)| {
                    let mut cv = IV;
                    for (i, (dst, &words)) in blocks
                        .iter_mut()
                        .zip(decision.scores.as_chunks::<16>().0)
                        .enumerate()
                    {
                        *dst = Block {
                            cv,
                            words,
                            len: 64,
                            flags: flags(i),
                            counter: 0,
                        };
                        cv = dst.blake();
                    }
                    digest.copy_from_slice(cv.map(u32::to_le_bytes).as_flattened());
                });
        }
        self.pin_iv(IV, first, n, 16);
        self.full_chunks(first, n, 0, true);
        pin_rows(&mut self.links, P(0, first, COUNTER), 64, 0, n * 16, 1);
        let span = Span {
            first,
            bytes: n * 1024,
            root: P(0, first + 15, OUT),
        };
        for i in 0..16 {
            span.bind_rows(
                &mut self.links,
                64 * i,
                P(1, 0, router::SCORES + 512 * i as u32),
                64,
                n,
                16,
                1,
            );
        }
        let dest = P(public, 0, 2);
        self.links.push(if n == 1 {
            Copy(span.root, dest, 256)
        } else {
            WireLink::CopyStride(span.root, dest, 256, n as u16, 16, 1)
        });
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
