//! The slot journal and the VM share one bank. Apply the unselected
//! changes here, then connect the last 32 blocks to the VM's debit input.
use super::*;
use spliff_core::srel::{
    HotwireLinkSpec, Port,
    WireLink::{self, Copy, Pin},
};
use std::ops::Range;

const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const PARENT: u32 = 4;
const CV: u32 = 514;
const MSG: u32 = 770;
const LEN: u32 = 1282;
const COUNTER: u32 = 1346;

pub(super) struct Journal {
    hash: u16,
    links: Vec<WireLink>,
    initial: [u16; 1024],
    state: [u16; 1024],
    // 16 words each for removed, added and next, then 32 signed wraps.
    rows: Vec<[u32; 50]>,
    stack: Vec<u32>,
}

fn fixed(links: &mut Vec<WireLink>, Port(t, r, w): Port, bytes: &[u8]) {
    for (j, b) in bytes.chunks(8).enumerate() {
        let mut word = [0; 8];
        word[..b.len()].copy_from_slice(b);
        links.push(Pin(
            Port(t, r, w + 64 * j as u32),
            b.len() as u8 * 8,
            u64::from_le_bytes(word),
        ));
    }
}

fn zero_block(links: &mut Vec<WireLink>, Port(t, r, w): Port) {
    for j in 0..8 {
        links.push(WireLink::PinStride(Port(t, r, w + 64 * j), 64, 0, 32, 1));
    }
}

impl Journal {
    pub(super) fn new(w: &Witness, initial: [u16; 1024]) -> Self {
        let mut j = Self {
            hash: w.srel.tables.len() as u16,
            links: vec![],
            initial,
            state: [0; 1024],
            rows: vec![],
            stack: Vec::new(),
        };
        // The first transition is 0 - 0 + the authenticated starting lattice.
        zero_block(&mut j.links, Port(j.hash + 1, 0, 2));
        zero_block(&mut j.links, Port(j.hash + 1, 0, 514));
        j.apply(&[0; 1024], &initial);
        j
    }

    fn apply(&mut self, neg: &[u16; 1024], pos: &[u16; 1024]) {
        self.rows.reserve(32);
        for start in (0..1024).step_by(32) {
            let mut row = [0; 50];
            for lane in 0..32 {
                let i = start + lane;
                let sum = i32::from(self.state[i]) - i32::from(neg[i]) + i32::from(pos[i]);
                self.state[i] = sum as u16;
                for (field, x) in [neg[i], pos[i], self.state[i]].into_iter().enumerate() {
                    row[16 * field + lane / 2] |= u32::from(x) << (16 * (lane % 2));
                }
                row[48 + lane / 16] |= ((sum >> 16) as u32 & 3) << (2 * (lane % 16));
            }
            self.rows.push(row);
        }
    }

    // xof emits the tree in postorder, with 32 copies of its root.
    // Only the counter varies between these copies. The key fixes the
    // shape, domain flags, padding and account identity of both images.
    fn image(
        &mut self,
        blocks: &[Block],
        span: Range<usize>,
        key: &Digest,
        wire: u32,
    ) -> Result<()> {
        let first = u32::try_from(self.rows.len())?;
        first.checked_add(31).ok_or("too many lattice rows")?;
        let dest = Port(self.hash + 1, first, wire);
        if span.is_empty() {
            zero_block(&mut self.links, dest);
            return Ok(());
        }
        if span.len() < 32 || span.end > blocks.len() {
            return Err("invalid XOF block range".into());
        }
        let root = u32::try_from(span.end - 1)? - 31;
        let p = |r, w| Port(self.hash, r, w);
        let stack = &mut self.stack;
        stack.clear();
        // The final 32 key bytes span at most two leaf blocks.
        let mut tail = [None; 2];
        for index in span {
            let b = &blocks[index];
            let r = index as u32;
            if r <= root {
                self.links.push(Pin(
                    p(r, LEN),
                    64,
                    u64::from(b.len) | u64::from(b.flags) << 32,
                ));
                if b.flags & (CHUNK_START | PARENT) != 0 {
                    fixed(
                        &mut self.links,
                        p(r, CV),
                        IV.map(u32::to_le_bytes).as_flattened(),
                    );
                } else {
                    self.links.push(Copy(p(r - 1, 2), p(r, CV), 256));
                }
                if b.flags & PARENT != 0 {
                    for offset in [256, 0] {
                        self.links.push(Copy(
                            p(stack.pop().ok_or("missing XOF child")?, 2),
                            p(r, MSG + offset),
                            256,
                        ));
                    }
                } else {
                    tail = [Some((r, b.len as usize)), tail[0]];
                    fixed(
                        &mut self.links,
                        p(r, MSG + 8 * b.len),
                        &[0; 64][b.len as usize..],
                    );
                }
                if b.flags & (CHUNK_END | PARENT) != 0 {
                    stack.push(r);
                }
            }
            self.links.push(Pin(p(r, COUNTER), 64, b.counter));
        }
        copy_rows(&mut self.links, p(root, CV), p(root + 1, CV), 832, 31, 1);
        copy_rows(&mut self.links, p(root, 2), dest, 512, 32, 1);
        if stack.as_slice() != [root] {
            return Err("malformed XOF tree".into());
        }
        let mut end = key.len();
        for (r, len) in tail.into_iter().flatten() {
            let n = end.min(len);
            fixed(
                &mut self.links,
                p(r, MSG + 8 * (len - n) as u32),
                &key[end - n..end],
            );
            end -= n;
            if end == 0 {
                return Ok(());
            }
        }
        Err("short account image".into())
    }

    pub(super) fn record(
        &mut self,
        blocks: &[Block],
        before: Range<usize>,
        after: Range<usize>,
        key: &Digest,
        neg: &[u16; 1024],
        pos: &[u16; 1024],
    ) -> Result<()> {
        self.image(blocks, before, key, 514)?;
        self.image(blocks, after, key, 1026)?;
        self.apply(neg, pos);
        Ok(())
    }

    pub(super) fn emit(mut self, w: &mut Witness, blocks: Vec<Block>) -> Result<()> {
        if blocks.is_empty() {
            return Err("empty background journal".into());
        }
        let mut xof = hashes::xof_block();
        xof.name = "bank_xof".into();
        w.packed(xof, blocks.len(), move |out| {
            out.words(28, |i, j| blocks[i].field(j))
        });
        let mut spec = table("lt_hash_delta", 4 * 512 + 64);
        delta(&mut spec, [2, 514, 1026, 1538], 2050);
        let n = self.rows.len();
        let id = w.packed(spec, n, move |out| {
            out.words(66, |i, j| match j {
                0..16 if i < 32 => 0,
                0..16 => self.rows[i - 32][32 + j],
                _ => self.rows[i][j - 16],
            });
        });
        // Every address recurs exactly 32 physical rows later. Bind the
        // entire previous block, including all 16 bits of each coordinate.
        copy_rows(
            &mut self.links,
            Port(id, 0, 1538),
            Port(id, 32, 2),
            512,
            n - 32,
            1,
        );
        // Bind the starting lattice in rows 0..32 of lt_hash_delta to its
        // public SHA-256 digest in bank_pre_lattice instead of pinning it in the key.
        let pre_bytes = self.initial.map(u16::to_le_bytes);
        let mut sha = Vec::with_capacity(33);
        let digest = sha_chain(&mut sha, IV, 0, &[pre_bytes.as_flattened()]);
        let mut pre_spec = public_table("bank_pre_lattice", 256, 256);
        for i in 0..8u32 {
            let mut terms = Vec::with_capacity(64);
            for j in 0..4u32 {
                for b in 0..8u32 {
                    let shift = (8 * j + b) as u8;
                    terms.push((2 + 32 * i + 8 * j + b, 1, shift));
                    terms.push((258 + 32 * i + 8 * (3 - j) + b, -1, shift));
                }
            }
            pre_spec.constraints.push(SparseRow::weighted(terms));
        }
        let pre_words: [u32; 8] = std::array::from_fn(|i| {
            u32::from_be_bytes(digest[4 * i..4 * i + 4].try_into().unwrap())
        });
        let pub_id = w.output_table(pre_spec, 1, Some(digest.to_vec()), 1, move |_, r| {
            for word in pre_words {
                r.put(word.into(), 32);
            }
        });
        let sha_id = w.srel.tables.len() as u16;
        fixed(
            &mut self.links,
            Port(sha_id, 0, 258),
            IV.map(u32::to_le_bytes).as_flattened(),
        );
        copy_rows(
            &mut self.links,
            Port(sha_id, 0, 2),
            Port(sha_id, 1, 258),
            256,
            32,
            1,
        );
        for j in 0..64 {
            copy_rows(
                &mut self.links,
                Port(sha_id, 0, 514 + 8 * (j ^ 3)),
                Port(id, 0, 1026 + 8 * j),
                8,
                32,
                1,
            );
        }
        fixed(
            &mut self.links,
            Port(sha_id, 32, 514),
            sha[32].words.map(u32::to_le_bytes).as_flattened(),
        );
        self.links.push(Copy(
            Port(sha_id, sha.len() as u32 - 1, 2),
            Port(pub_id, 0, 258),
            256,
        ));
        hashes::compressions(w, Hash::Sha256, sha)?;
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: self.links,
        });
        Ok(())
    }
}

pub(super) fn wrap(row: [u16; 4]) -> u64 {
    let [a, b, c, d] = row.map(i32::from);
    (((a - b + c - d) >> 16) & 3) as u64
}

// One signed two-bit wrap for each old - removed + added - new.
pub(super) fn delta(t: &mut TableSpec, ports: [u32; 4], carry: u32) {
    for lane in 0..32 {
        let mut terms = vec![(carry + 2 * lane, -1, 16), (carry + 2 * lane + 1, 1, 17)];
        for (base, k) in ports.into_iter().zip([1, -1, 1, -1]) {
            terms.extend((0..16).map(|j| (base + 16 * lane + j, k, j as u8)));
        }
        t.constraints.push(SparseRow::weighted(terms));
    }
}

#[test]
fn signed_lattice_wraps() {
    let mut t = table("wraps", 4 * 512 + 64);
    delta(&mut t, [2, 514, 1026, 1538], 2050);
    let mut hints = vec![false; t.num_hints as usize];
    for i in 0..32 {
        let row = [
            [0, 65535, 0, 1],
            [65535, 0, 65535, 65534],
            [1, 0, 65534, 65535],
            [65535, 65535, 0, 0],
        ][i % 4];
        for (k, x) in row.into_iter().enumerate() {
            for b in 0..16 {
                hints[512 * k + 16 * i + b] = x >> b & 1 != 0;
            }
        }
        for b in 0..2 {
            hints[2048 + 2 * i + b] = wrap(row) >> b & 1 != 0;
        }
    }
    let mut row = t.checked_row(&[], &hints).unwrap();
    for i in 2..row.len() {
        row[i] ^= true;
        assert!(!t.check_assignment(&row));
        row[i] ^= true;
    }
}
