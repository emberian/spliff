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
// B4 bounds each physical table separately. Put the delta table first
// so that successive XOF tables have consecutive indices.
const XOF_ROWS: u32 = 1 << 18;

// Six pairs plus both endpoints fit below 8192 wires per row, including
// the signed wrap. No consumer observes an intermediate lattice.
const PAIRS: usize = 6;
const FIELDS: usize = 2 * PAIRS + 2;
pub(super) const NEXT: u32 = 2 + (FIELDS as u32 - 1) * 512;

pub(super) struct Journal {
    delta: u16,
    links: Vec<WireLink>,
    initial: [u16; 1024],
    state: [u16; 1024],
    rows: Vec<[[u16; 32]; FIELDS]>,
    pending: usize,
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
            delta: w.srel.tables.len() as u16,
            links: vec![],
            initial,
            state: [0; 1024],
            rows: vec![],
            pending: 0,
            stack: Vec::new(),
        };
        // The first transition is 0 - 0 + the authenticated starting lattice.
        zero_block(&mut j.links, Port(j.delta, 0, 2));
        zero_block(&mut j.links, Port(j.delta, 0, 514));
        j.apply(&[0; 1024], &initial);
        j
    }

    fn apply(&mut self, neg: &[u16; 1024], pos: &[u16; 1024]) {
        if self.pending == 0 {
            self.rows.resize(self.rows.len() + 32, [[0; 32]; FIELDS]);
        }
        let first = self.rows.len() - 32;
        let field = 1 + 2 * self.pending;
        for (i, state) in self.state.iter_mut().enumerate() {
            let row = &mut self.rows[first + i / 32];
            let lane = i % 32;
            if self.pending == 0 {
                row[0][lane] = *state;
            }
            row[field][lane] = neg[i];
            row[field + 1][lane] = pos[i];
            *state = state.wrapping_sub(neg[i]).wrapping_add(pos[i]);
            row[FIELDS - 1][lane] = *state;
        }
        self.pending = (self.pending + 1) % PAIRS;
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
        let first = u32::try_from(self.rows.len() - if self.pending == 0 { 0 } else { 32 })?;
        first.checked_add(31).ok_or("too many lattice rows")?;
        let dest = Port(self.delta, first, wire + 1024 * self.pending as u32);
        if span.is_empty() {
            zero_block(&mut self.links, dest);
            return Ok(());
        }
        if span.len() < 32 || span.end > blocks.len() {
            return Err("invalid XOF block range".into());
        }
        let root = u32::try_from(span.end - 1)? - 31;
        let base = self.delta + 1;
        let p = |r: u32, w| Port(base + (r / XOF_ROWS) as u16, r % XOF_ROWS, w);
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
        // The 32 output blocks can straddle a table boundary. In that
        // case emit the cross-table edge explicitly before compaction.
        if p(root, CV).0 == p(root + 31, CV).0 {
            copy_rows(&mut self.links, p(root, CV), p(root + 1, CV), 832, 31, 1);
            copy_rows(&mut self.links, p(root, 2), dest, 512, 32, 1);
        } else {
            for i in 0..32 {
                if i != 0 {
                    self.links.push(Copy(p(root + i - 1, CV), p(root + i, CV), 832));
                }
                self.links.push(Copy(p(root + i, 2), Port(dest.0, first + i, dest.2), 512));
            }
        }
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
        let n = self.rows.len();
        if self.pending != 0 {
            for field in 1 + 2 * self.pending..FIELDS - 1 {
                let p = Port(
                    self.delta,
                    u32::try_from(n - 32)?,
                    2 + 512 * field as u32,
                );
                zero_block(&mut self.links, p);
            }
        }
        let mut spec = table(
            "lt_hash_delta",
            FIELDS as u32 * 512 + 32 * wrap_bits(FIELDS),
        );
        delta::<FIELDS>(
            &mut spec,
            std::array::from_fn(|i| 2 + i as u32 * 512),
            NEXT + 512,
        );
        let id = w.table(spec, n, move |i, out| {
            let fields = &self.rows[i];
            for field in fields {
                for &x in field {
                    out.put(x.into(), 16);
                }
            }
            for lane in 0..32 {
                out.put(wrap(fields.map(|f| f[lane])), wrap_bits(FIELDS) as usize);
            }
        });
        assert_eq!(id, self.delta);
        let blocks = std::sync::Arc::new(zeroize::Zeroizing::new(blocks));
        for start in (0..blocks.len()).step_by(XOF_ROWS as usize) {
            let mut spec = hashes::account_xof_block();
            spec.name = "bank_xof".into();
            let rows = (blocks.len() - start).min(XOF_ROWS as usize);
            let source = blocks.clone();
            w.packed(spec, rows, move |out| {
                out.words(28, |i, j| source[start + i].field(j));
            });
        }
        // Every address recurs exactly 32 physical rows later. Bind the
        // entire previous block, including all 16 bits of each coordinate.
        copy_rows(
            &mut self.links,
            Port(id, 0, NEXT),
            Port(id, 32, 2),
            512,
            n - 32,
            1,
        );
        // Bind the starting lattice in rows 0..32 of lt_hash_delta to its
        // public SHA-256 digest in bank_pre_lattice instead of pinning it in the key.
        let pre_bytes = self.initial.map(u16::to_le_bytes);
        let mut sha = Vec::with_capacity(33);
        let digest = pre_lattice_digest(&self.initial);
        if sha_chain(&mut sha, IV, 0, &[pre_bytes.as_flattened()]) != digest {
            return Err("starting lattice SHA trace mismatch".into());
        }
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
        let mut hw = HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: self.links,
        };
        bindings::compact(&mut hw);
        w.srel.hotwire = Some(hw);
        Ok(())
    }
}

// With p pairs, old - removed + added ... - new is a multiple
// of 2^16 strictly between -(p+1)*2^16 and (p+1)*2^16.
pub(super) const fn wrap_bits(fields: usize) -> u32 {
    (fields - 2).ilog2() + 1
}

pub(super) fn wrap<const N: usize>(row: [u16; N]) -> u64 {
    let sum: i32 = row
        .chunks_exact(2)
        .map(|p| i32::from(p[0]) - i32::from(p[1]))
        .sum();
    assert_eq!(sum as u16, 0);
    (sum >> 16) as u64 & ((1 << wrap_bits(N)) - 1)
}

pub(super) fn delta<const N: usize>(t: &mut TableSpec, ports: [u32; N], carry: u32) {
    assert!(N >= 4 && N % 2 == 0);
    let bits = wrap_bits(N);
    for lane in 0..32 {
        let mut terms = Vec::with_capacity(16 * N + bits as usize);
        for j in 0..bits {
            terms.push((
                carry + bits * lane + j,
                if j + 1 == bits { 1 } else { -1 },
                16 + j as u8,
            ));
        }
        for (base, k) in ports.into_iter().zip([1, -1].into_iter().cycle()) {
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
