//! Link the signed FEC roots to the SHA table, the two ledger markers,
//! the block id tree and the exact footer bytes used by FastFinal.
//! These captures have a single-packet header and footer.
use super::*;

const LEAF: &[u8] = b"\0SOLANA_MERKLE_SHREDS_LEAF";
const NODE: &[u8] = b"\x01SOLANA_MERKLE_SHREDS_NODE";
const PAYLOAD: usize = 26 + 88 - 64;
const LEAF_BLOCKS: usize = 17;
const DEPTH: usize = 6;

pub(in super::super) struct BlockClaim {
    pub slot: u64,
    pub id: Digest,
    pub bank: Digest,
    pub bank_start: usize,
    pub fec: usize,
}
struct LedgerHash<'a> {
    c: &'a Circuit,
    t: u16,
}
impl LedgerHash<'_> {
    fn input(&self, start: usize, byte: usize) -> Port {
        sha::sha_byte(self.t, start, 514, byte)
    }
    fn digest(&self, end: usize, byte: usize) -> Port {
        sha::sha_byte(self.t, end, 2, byte)
    }
    fn pin(&self, start: usize, mut byte: usize, mut src: &[u8]) {
        // SHA words are stored least significant bit first. Batch aligned
        // pairs of words into a single Pin where possible.
        while !src.is_empty() {
            if byte % 4 == 0 && src.len() >= 4 {
                let n = if byte % 64 != 60 && src.len() >= 8 {
                    8
                } else {
                    4
                };
                let mut b = [0; 8];
                for j in 0..n {
                    b[j ^ 3] = src[j];
                }
                self.c.pin(self.input(start, byte + 3), &b[..n]);
                byte += n;
                src = &src[n..];
            } else {
                self.c.pin(self.input(start, byte), &src[..1]);
                byte += 1;
                src = &src[1..];
            }
        }
    }
    fn chain(&self, start: usize, n: usize) {
        self.c.pin(
            Port(self.t, start as u32, 258),
            &IV.map(u32::to_le_bytes).concat(),
        );
        let blocks = (n + 9).div_ceil(64);
        for j in 1..blocks {
            self.c.copy(
                Port(self.t, (start + j - 1) as u32, 2),
                Port(self.t, (start + j) as u32, 258),
                256,
            );
        }
        let mut pad = vec![0; 64 * blocks - n - 8];
        pad[0] = 128;
        pad.extend((8 * n as u64).to_be_bytes());
        self.pin(start, n, &pad);
    }
    fn node(&self, row: usize, left: Option<usize>, right: Option<usize>) {
        self.chain(row, NODE.len() + 40);
        self.pin(row, 0, NODE);
        for (i, child) in [left, right].into_iter().enumerate() {
            if let Some(end) = child {
                for j in 0..20 {
                    self.c.copy(
                        self.digest(end, j),
                        self.input(row, NODE.len() + 20 * i + j),
                        8,
                    );
                }
            }
        }
    }
    fn leaf(&self, end: usize) -> usize {
        end + 1 - LEAF_BLOCKS - DEPTH * 2
    }
    fn slot(&self, slot: u64, leaders: &[Leader]) -> usize {
        for (k, leader) in leaders.iter().enumerate() {
            for (j, &end) in leader.sha_rows.iter().enumerate() {
                let start = self.leaf(end);
                self.chain(start, LEAF.len() + 1019);
                self.pin(start, 0, LEAF);
                self.pin(
                    start,
                    LEAF.len(),
                    &[
                        &[0x96][..],
                        &slot.to_le_bytes(),
                        &((32 * k + j) as u32).to_le_bytes(),
                        &50093u16.to_le_bytes(),
                        &((32 * k) as u32).to_le_bytes(),
                        &1u16.to_le_bytes(),
                    ]
                    .concat(),
                );
                if k != 0 {
                    for d in 0..32 {
                        self.c.copy(
                            self.digest(leaders[k - 1].sha_rows[0], d),
                            self.input(start, LEAF.len() + 1051 - 64 + d),
                            8,
                        );
                    }
                }
                for level in 0..DEPTH {
                    let row = start + LEAF_BLOCKS + 2 * level;
                    let left = (j >> level) & 1 == 0;
                    self.node(row, left.then_some(row - 1), (!left).then_some(row - 1));
                }
            }
        }
        let mut roots: Vec<_> = leaders.iter().map(|s| s.sha_rows[0]).collect();
        let head = self.leaf(roots[0]);
        self.pin(head, PAYLOAD - 2, &142u16.to_le_bytes());
        self.pin(head, PAYLOAD + 14, &(slot - 1).to_le_bytes());
        self.pin(head, PAYLOAD, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 41, 0, 1]);
        let mut row = leaders.last().unwrap().sha_rows[31] + 1;
        self.chain(row, 44);
        for j in 0..40 {
            self.c
                .copy(self.input(head, PAYLOAD + 14 + j), self.input(row, j), 8);
        }
        self.pin(row, 40, &(roots.len() as u32).to_le_bytes());
        roots.push(row);
        row += 1;
        while roots.len() > 1 {
            roots = roots
                .chunks(2)
                .map(|pair| {
                    self.node(row, Some(pair[0]), pair.last().copied());
                    row += 2;
                    row - 1
                })
                .collect();
        }
        roots[0]
    }
    fn footer(&self, leaders: &[Leader]) -> usize {
        let packet = &leaders[leaders.len() - 2];
        let start = self.leaf(packet.sha_rows[0]);
        self.pin(start, PAYLOAD - 2, &packet.first_size.to_le_bytes());
        self.pin(
            start,
            PAYLOAD + 11,
            &(packet.first_size - 88 - 13).to_le_bytes(),
        );
        self.pin(start, PAYLOAD, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]);
        self.pin(start, PAYLOAD + 13, &[1]);
        start
    }
}

pub(super) fn bind(
    c: &Circuit,
    sha_table: u16,
    claim: &BlockClaim,
    leaders: &[Leader],
    vote: Port,
    quorum: u16,
    cert: &Cert,
) {
    let h = LedgerHash { c, t: sha_table };
    let (own, next) = leaders.split_at(claim.fec);
    let id = h.slot(claim.slot, own);
    let footer = h.footer(own);
    // Bind the outer bank digest to both the signed footer and the
    // SBNK SHA-256 computation over the inner digest and post lattice.
    h.chain(claim.bank_start, 72);
    h.chain(claim.bank_start + 2, 32 + 2048);
    c.copy(
        Port(sha_table, claim.bank_start as u32 + 1, 2),
        Port(sha_table, claim.bank_start as u32 + 2, 514),
        256,
    );
    let public = c.row(
        "solana_block",
        || {
            let mut t = public_table(64 + 512);
            for i in 0..64 {
                linear(&mut t, [(2 + i, 1), (1, -((claim.slot >> i & 1) as i8))]);
            }
            t
        },
        &[&claim.slot.to_le_bytes()[..], &claim.bank, &claim.id].concat(),
    );
    for j in 0..32 {
        c.copy(at(public, 64 + 8 * j), h.input(footer, PAYLOAD + 14 + j), 8);
        c.copy(
            at(public, 64 + 8 * j),
            h.digest(claim.bank_start + 34, j),
            8,
        );
        c.copy(at(public, 320 + 8 * j), h.digest(id, j), 8);
    }
    let signed = if next.is_empty() {
        c.pin(at(vote, 8), &482653432u64.to_le_bytes());
        footer
    } else {
        h.slot(claim.slot + 1, next);
        let head = h.leaf(next[0].sha_rows[0]);
        for j in 0..32 {
            c.copy(at(public, 320 + 8 * j), h.input(head, PAYLOAD + 22 + j), 8);
        }
        c.copy(at(vote, 8), public, 64);
        c.copy(at(vote, 72), at(public, 320), 256);
        h.footer(next)
    };

    let f = PAYLOAD + 13;
    h.pin(signed, f + 41, &[cert.agent]);
    let start = f + 43 + cert.agent as usize;
    h.pin(signed, start - 1, &[1]);
    for j in 0..136 {
        let off = if j < 40 { 1 + j } else { 3 + j };
        c.copy(at(vote, 8 * off), h.input(signed, start + j), 8);
    }
    let map = start + 136;
    let len = cert.bits.div_ceil(8);
    h.pin(signed, map, &((3 + len) as u16).to_le_bytes());
    h.pin(signed, map + 2, &[0]);
    h.pin(signed, map + 3, &(cert.bits as u16).to_le_bytes());
    let mask = Port(quorum, 0, 2);
    for i in 0..len {
        c.copy(
            at(mask, 8 * i),
            h.input(signed, map + 5 + i),
            8.min(cert.bits - 8 * i),
        );
    }
    c.bit(at(mask, cert.bits - 1), true);
    for i in cert.bits..8 * len {
        c.bit(at(h.input(signed, map + 5 + i / 8), i % 8), false);
    }
    for i in cert.bits..644 {
        c.bit(at(mask, i), false);
    }
    h.pin(signed, map + 5 + len, &[0]);
}
