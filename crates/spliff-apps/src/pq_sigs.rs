//! Native batch records use the byte order of apps/pq-signatures/cuda/fixture.cpp.
//! Tree verification keys are built from the suite and batch size alone. In
//! particular neither a Merkle direction nor a private digit selects a link.
use super::*;
use hashes::{sha_chain, Block, Hash, IV};
use rayon::prelude::*;
use spliff_core::{
    srel::{Port, WireLink},
    HotwireLinkSpec,
};
use std::{path::Path, sync::Arc};
use zeroize::Zeroizing;

fn read_batch(path: &Path, limit: usize) -> Result<Zeroizing<Vec<u8>>> {
    use std::io::Read;

    let file = std::fs::File::open(path)?;
    let mut data = Zeroizing::new(Vec::with_capacity(limit + 1));
    file.take(limit as u64 + 1).read_to_end(&mut data)?;
    if data.len() > limit {
        return Err("signature batch exceeds suite limit".into());
    }
    Ok(data)
}

mod nodes;
mod shake_slh;
mod sponge;
use nodes::*;

#[derive(Default, zeroize::ZeroizeOnDrop)]
struct Auxiliary {
    // Seeded SHA chaining value, or the four BLAKE3 seed words.
    key: [u32; 8],
    index: u32,
    addresses: [(u64, u32); 7],
    pairs: Vec<([u8; 32], u32)>,
    digests: Vec<Node>,
    wots: Vec<(Node, u8)>,
    chains: Vec<Chain>,
    steps: Vec<Step>,
}

#[derive(zeroize::Zeroize)]
struct Chain {
    digit: u8,
    start: Node,
    end: Node,
    clock: usize,
}

#[derive(zeroize::Zeroize)]
struct Step {
    chain: u8,
    stage: u8,
    input: Node,
    clock: usize,
}

// Each layer has 58 starts, exactly 3*58 - 106 active hashes and 58 ends.
const ACTIVE: usize = 3 * 58 - 106;
const CYCLES: usize = 2 * 58 + ACTIVE;

// The general stream contains only seed, message, FORS leaf and
// multi-block hashes. Fixed-size node hashes live in their own rows.
struct Trace<'a> {
    rows: &'a mut [Block],
    written: usize,
    aux: &'a mut Auxiliary,
}

impl Trace<'_> {
    fn push(&mut self, b: Block) {
        self.rows[self.written] = b;
        self.written += 1;
    }
}

impl Extend<Block> for Trace<'_> {
    fn extend<I: IntoIterator<Item = Block>>(&mut self, iter: I) {
        for block in iter {
            self.push(block);
        }
    }
}

type Node = [u8; 16];
fn node(bytes: &[u8]) -> Node {
    bytes[..16].try_into().unwrap()
}
fn pair(rows: &mut Trace, cur: Node, sibling: &[u8], pos: u32) -> [u8; 32] {
    let right = pos & 1 != 0;
    let mut b = [0; 32];
    let mask = 0u8.wrapping_sub(right as u8);
    for i in 0..16 {
        let swap = (cur[i] ^ sibling[i]) & mask;
        b[i] = cur[i] ^ swap;
        b[16 + i] = sibling[i] ^ swap;
    }
    rows.aux.pairs.push((b, pos));
    b
}

fn seed(rows: &mut Trace, seed: &[u8]) -> [u32; 8] {
    let mut b = [0; 64];
    b[..16].copy_from_slice(seed);
    let mut row = Block::new(IV, &b, 0);
    row.words = row.words.map(u32::swap_bytes);
    rows.push(row);
    row.sha()
}

// All seeded SHA nodes fit in the block following the seed. Use the
// native compressor directly, keeping that block off the general stream.
fn sha_node(mut cv: [u32; 8], addr: &[u8], message: &[u8]) -> Node {
    let n = addr.len() + message.len();
    let mut block = [0; 64];
    block[..addr.len()].copy_from_slice(addr);
    block[addr.len()..n].copy_from_slice(message);
    block[n] = 128;
    block[56..].copy_from_slice(&((64 + n as u64) * 8).to_be_bytes());
    sha2::compress256(&mut cv, &[block.into()]);
    std::array::from_fn(|i| cv[i / 4].to_be_bytes()[i % 4])
}

fn slh_digits(v: Node) -> [u8; 35] {
    let mut digits = [0u8; 35];
    for (d, b) in digits.chunks_exact_mut(2).zip(v) {
        d.copy_from_slice(&[b >> 4, b & 15]);
    }
    let sum: u16 = digits[..32].iter().map(|x| 15 - *x as u16).sum();
    digits[32..].copy_from_slice(&[(sum >> 8) as u8, (sum >> 4) as u8 & 15, sum as u8 & 15]);
    digits
}

fn slh(rows: &mut Trace, rec: &[u8]) -> Node {
    let pk = &rec[..32];
    let msg = &rec[32..64];
    let sig = &rec[64..];
    let input_iv = seed(rows, &pk[..16]);
    rows.aux.key = input_iv;
    let h = sha_chain(rows, IV, 0, &[&sig[..16], pk, &[0, 0], msg]);
    let d = sha_chain(rows, IV, 0, &[&sig[..16], &pk[..16], &h, &[0; 4]]);
    let hash = |t: &mut Trace, layer: u8, tree: u64, typ: u8, k: u32, x: u32, y: u32, m: &[u8]| {
        let mut addr = [0; 22];
        addr[0] = layer;
        addr[1..9].copy_from_slice(&tree.to_be_bytes());
        addr[9] = typ;
        addr[10..14].copy_from_slice(&k.to_be_bytes());
        addr[14..18].copy_from_slice(&x.to_be_bytes());
        addr[18..22].copy_from_slice(&y.to_be_bytes());
        if typ == 0 || typ == 2 || (typ == 3 && x != 0) {
            sha_node(input_iv, &addr, m)
        } else {
            node(&sha_chain(t, input_iv, 64, &[&addr, m]))
        }
    };
    slh_body(rows, sig, &d, hash)
}

// Both 128s parameter sets use the same FORS, WOTS+ and XMSS geometry.
fn slh_body(
    rows: &mut Trace,
    sig: &[u8],
    d: &[u8],
    mut hash: impl FnMut(&mut Trace, u8, u64, u8, u32, u32, u32, &[u8]) -> Node,
) -> Node {
    let mut tree = u64::from_be_bytes(d[20..28].try_into().unwrap()) & ((1 << 54) - 1);
    let mut leaf = u16::from_be_bytes([d[28], d[29]]) as u32 & 511;
    let mut roots = [[0; 16]; 14];
    let mut path = sig[16..].chunks_exact(16);
    for j in 0..14 {
        let idx = (0..12).fold(0, |acc, b| {
            let bit = j * 12 + b;
            acc * 2 + ((d[bit / 8] >> (7 - bit % 8)) & 1) as u32
        });
        let mut pos = ((j as u32) << 12) | idx;
        let mut v = hash(rows, 0, tree, 3, leaf, 0, pos, path.next().unwrap());
        for level in 1..=12 {
            let lr = pair(rows, v, path.next().unwrap(), pos);
            pos >>= 1;
            v = hash(rows, 0, tree, 3, leaf, level, pos, &lr);
        }
        roots[j] = v;
    }
    let mut v = hash(rows, 0, tree, 4, leaf, 0, 0, roots.as_flattened());
    for layer in 0..7 {
        rows.aux.addresses[layer as usize] = (tree, leaf);
        rows.aux.digests.push(v);
        let digits = slh_digits(v);
        let mut ends = [[0; 16]; 35];
        for (i, digit) in digits.into_iter().enumerate() {
            let mut a = node(path.next().unwrap());
            for step in 0..15 {
                let b = hash(rows, layer, tree, 0, leaf, i as u32, step, &a);
                let active = step >= digit as u32;
                if step % 3 == 0 {
                    let flags = (7 << digit.saturating_sub(step as u8).min(3)) & 7;
                    rows.aux.wots.push((a, flags));
                }
                let mask = 0u8.wrapping_sub(active as u8);
                for (x, y) in a.iter_mut().zip(b) {
                    *x ^= (*x ^ y) & mask;
                }
            }
            ends[i] = a;
        }
        v = hash(rows, layer, tree, 1, leaf, 0, 0, ends.as_flattened());
        let mut pos = leaf;
        for level in 1..=9 {
            let lr = pair(rows, v, path.next().unwrap(), pos);
            pos >>= 1;
            v = hash(rows, layer, tree, 2, 0, level, pos, &lr);
        }
        leaf = tree as u32 & 511;
        tree >>= 9;
    }
    v
}

fn lean(rows: &mut Trace, sha: bool, rec: &[u8]) -> Result<Node> {
    let seed_bytes = &rec[..16];
    let idx = u32::from_le_bytes(rec[64..68].try_into()?);
    rows.aux.index = idx;
    let iv = if sha { seed(rows, seed_bytes) } else { IV };
    rows.aux.key = if sha {
        iv
    } else {
        Block::new(IV, seed_bytes, 0).words[..8].try_into()?
    };
    let mut msg = [0; 48];
    msg[..32].copy_from_slice(&rec[32..64]);
    let mut len = 32;
    for (layer, sig) in rec[68..].chunks_exact(1200).enumerate() {
        let e = idx >> (16 * layer);
        let hash = |rows: &mut Trace, tag: u8, hi: u32, lo: u32, m: &[u8]| {
            let mut addr = [0; 16];
            addr[..4].copy_from_slice(&lo.to_le_bytes());
            addr[4..8].copy_from_slice(
                &(hi | ((layer as u32) << 23) | ((tag as u32) << 24)).to_le_bytes(),
            );
            if tag != 12 && tag != 2 {
                if sha {
                    return sha_node(iv, &addr, m);
                }
                let mut block = [0; 64];
                block[..16].copy_from_slice(seed_bytes);
                block[16..32].copy_from_slice(&addr);
                block[32..].copy_from_slice(m);
                let cv = Block::new(IV, &block, 11).blake();
                return std::array::from_fn(|i| cv[i / 4].to_le_bytes()[i % 4]);
            }
            if sha {
                return node(&sha_chain(rows, iv, 64, &[&addr, m]));
            }
            let mut buf = [0; 32 + 58 * 16];
            let data = &mut buf[..32 + m.len()];
            data[..16].copy_from_slice(seed_bytes);
            data[16..32].copy_from_slice(&addr);
            data[32..].copy_from_slice(m);
            let mut cv = IV;
            for (i, chunk) in data.chunks(64).enumerate() {
                let flags = u32::from(i == 0) + 10 * u32::from((i + 1) * 64 >= data.len());
                let b = Block::new(cv, chunk, flags);
                cv = b.blake();
                rows.push(b);
            }
            std::array::from_fn(|i| cv[i / 4].to_le_bytes()[i % 4])
        };
        msg[len..len + 16].copy_from_slice(&sig[..16]);
        let digest = hash(rows, 12, 0, e, &msg[..len + 16]);
        let digits: [u8; 58] = std::array::from_fn(|i| (digest[i / 4] >> (2 * (i % 4))) & 3);
        if digits.iter().copied().sum::<u8>() != 106 || digest[14] >> 4 != 0 || digest[15] != 0 {
            return Err("invalid leanXMSS codeword".into());
        }
        rows.aux.digests.push(digest);
        let mut chains: [Node; 58] = std::array::from_fn(|i| node(&sig[16 + 16 * i..]));
        let mut clock = layer * CYCLES;
        for (j, value) in chains.iter_mut().enumerate() {
            let digit = digits[j];
            let start = *value;
            let begin = clock;
            clock += 1;
            for stage in digit..3 {
                let mut m = [0; 32];
                m[..16].copy_from_slice(value);
                m[16] = j as u8;
                let output = hash(rows, 1 + 32 * stage, 0, e, &m);
                rows.aux.steps.push(Step {
                    chain: j as u8,
                    stage,
                    input: *value,
                    clock,
                });
                *value = output;
                clock += 1;
            }
            rows.aux.chains.push(Chain {
                digit,
                start,
                end: *value,
                clock: begin,
            });
            clock += 1;
        }
        assert_eq!(clock, (layer + 1) * CYCLES);
        let mut v = hash(rows, 2, 0, e, chains.as_flattened());
        for (i, sibling) in sig[944..].chunks_exact(16).enumerate() {
            let lr = pair(rows, v, sibling, e >> i);
            v = hash(rows, 3, i as u32 + 1, e >> (i + 1), &lr);
        }
        msg[..16].copy_from_slice(&v);
        len = 16;
    }
    Ok(node(&msg))
}

// The hash ABI is [0, 1, digest, CV, block, (length, flags)]. The
// description below uses byte strings, low bit first *within* a byte.
// Only the SHA compression boundary reverses bytes within each word.
const HASH: u16 = 0;
const PUBLIC: u16 = 1;
const PATH: u16 = 2;
const WOTS: u16 = 3;
const BEGIN: u16 = 3;
const STEP: u16 = 4;
const END: u16 = 5;
const OUT: u32 = 2;
const CV: u32 = OUT + 256;
const MSG: u32 = CV + 256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Bit {
    Fixed(bool),
    Wire(Port),
    Private,
}
type Bits = Vec<Bit>;

fn wires(Port(t, r, w): Port, n: usize) -> Bits {
    (0..n as u32)
        .map(|i| Bit::Wire(Port(t, r, w + i)))
        .collect()
}
fn fixed(x: u64, n: usize) -> Bits {
    (0..n)
        .map(|i| Bit::Fixed(i < 64 && x >> i & 1 != 0))
        .collect()
}
fn be_bytes(bits: &[Bit], bytes: usize) -> Bits {
    assert!(bits.len() <= bytes * 8);
    let mut out = fixed(0, bytes * 8);
    for (i, &bit) in bits.iter().enumerate() {
        out[(bytes - 1 - i / 8) * 8 + i % 8] = bit;
    }
    out
}
fn swap_words(bits: &mut [Bit]) {
    assert_eq!(bits.len() % 32, 0);
    for word in bits.chunks_exact_mut(32) {
        for i in 0..16 {
            word.swap(i, i ^ 24);
        }
    }
}

// Compile one record once, then relocate its ports for the batch. The
// compiler sees no signature, statement or concrete compression block.
struct Wiring {
    sha: bool,
    row: u32,
    path: u32,
    links: Vec<WireLink>,
    previous: Bits,
}

impl Wiring {
    fn bind(&mut self, Port(t, r, w): Port, bits: &[Bit]) {
        let mut i = 0;
        while i < bits.len() {
            let dst = Port(t, r, w + i as u32);
            let start = i;
            match bits[i] {
                Bit::Private => i += 1,
                Bit::Fixed(_) => {
                    let mut value = 0;
                    while i < bits.len() && i - start < 64 {
                        let Bit::Fixed(bit) = bits[i] else { break };
                        value |= u64::from(bit) << (i - start);
                        i += 1;
                    }
                    self.links
                        .push(WireLink::Pin(dst, (i - start) as u8, value));
                }
                Bit::Wire(src) => {
                    i += 1;
                    while i < bits.len()
                        && bits[i] == Bit::Wire(Port(src.0, src.1, src.2 + (i - start) as u32))
                    {
                        i += 1;
                    }
                    self.links
                        .push(WireLink::Copy(src, dst, (i - start) as u16));
                }
            }
        }
    }

    // Repeated addresses and padding share aligned word runs.
    // Only syntactically identical bits may alias, never two openings.
    fn message(&mut self, row: u32, block: Bits) {
        let mut next = block.clone();
        for (i, (cur, prev)) in next
            .chunks_exact_mut(32)
            .zip(self.previous.chunks_exact(32))
            .enumerate()
        {
            if cur == prev && !cur.contains(&Bit::Private) {
                for (j, bit) in cur.iter_mut().enumerate() {
                    *bit = Bit::Wire(Port(HASH, row - 1, MSG + (32 * i + j) as u32));
                }
            }
        }
        self.bind(Port(HASH, row, MSG), &next);
        self.previous = block;
    }

    fn block(&mut self, cv: Option<Port>, mut block: Bits, flags: u32) -> Port {
        let row = self.row;
        self.row += 1;
        let input = Port(HASH, row, CV);
        if let Some(src) = cv {
            self.links.push(WireLink::Copy(src, input, 256));
        } else if row != 0 {
            self.links
                .push(WireLink::Copy(Port(HASH, 0, CV), input, 256));
        } else {
            for (i, pair) in IV.chunks_exact(2).enumerate() {
                self.links.push(WireLink::Pin(
                    Port(HASH, row, CV + 64 * i as u32),
                    64,
                    u64::from(pair[0]) | (u64::from(pair[1]) << 32),
                ));
            }
        }
        if self.sha {
            swap_words(&mut block);
        } else {
            let len = block.len() / 8;
            block.resize(512, Bit::Fixed(false));
            self.links.push(WireLink::Pin(
                Port(HASH, row, MSG + 512),
                64,
                len as u64 | (u64::from(flags) << 32),
            ));
        }
        assert_eq!(block.len(), 512);
        self.message(row, block);
        Port(HASH, row, OUT)
    }

    fn seed(&mut self, seed: &[Bit]) -> Port {
        let mut data = seed.to_vec();
        data.resize(512, Bit::Fixed(false));
        self.block(None, data, 0)
    }

    fn hash(&mut self, mut cv: Option<Port>, mut data: Bits) -> Bits {
        if self.sha {
            let len = data.len() + usize::from(cv.is_some()) * 512;
            data.extend(fixed(128, 8));
            data.resize(
                (data.len() + 64).next_multiple_of(512) - 64,
                Bit::Fixed(false),
            );
            data.extend(be_bytes(&fixed(len as u64, 64), 8));
        }
        for (i, block) in data.chunks(512).enumerate() {
            let flags = u32::from(i == 0) + 10 * u32::from((i + 1) * 512 >= data.len());
            cv = Some(self.block(cv, block.to_vec(), flags));
        }
        let mut out = wires(cv.unwrap(), 256);
        if self.sha {
            swap_words(&mut out);
        }
        out
    }

    // Store path and chain nodes in compression word order so aligned
    // 128-bit operands use a single link, including on SHA-256.
    fn node(&self, p: Port) -> Bits {
        let mut bits = wires(p, 128);
        if self.sha {
            swap_words(&mut bits);
        }
        bits
    }

    fn bind_node(&mut self, p: Port, mut value: Bits) {
        if self.sha {
            swap_words(&mut value);
        }
        self.bind(p, &value);
    }

    // Each row consumes consecutive direction bits of the same bound
    // address. The higher bits also enter every parent hash.
    fn merkle(
        &mut self,
        mut v: Bits,
        key: Port,
        pos: &[Bit],
        layer: usize,
        slh_addr: Option<(&[Bit], &[Bit])>,
    ) -> Bits {
        let layout = PathLayout::new(slh_addr.is_some(), self.sha);
        let fors = slh_addr.is_some_and(|(_, leaf)| !leaf.is_empty());
        let depth = if fors {
            12
        } else if layout.slh {
            9
        } else {
            16
        };
        for first in (0..depth).step_by(layout.levels) {
            let row = self.path;
            self.path += 1;
            let port = |wire| Port(PATH, row, wire);
            self.bind_node(port(layout.child), v);
            self.links.push(WireLink::Copy(
                key,
                port(layout.key),
                key_bits(self.sha) as u16,
            ));
            let mut address = pos[first..].to_vec();
            address.resize((layout.addr - layout.pos) as usize, Bit::Fixed(false));
            if let Some((tree, leaf)) = slh_addr {
                address.extend(tree);
                address.resize(16 + 54, Bit::Fixed(false));
                address.extend(leaf);
                address.resize(16 + 63, Bit::Fixed(false));
            }
            address.extend(fixed(
                layout.code(layer, fors, first + 1),
                (layout.child - layout.tag) as usize,
            ));
            self.bind(port(layout.pos), &address);
            v = self.node(port(layout.child + 128));
        }
        v
    }

    fn slh(&mut self, public: &[Bit]) -> Bits {
        let pk = &public[..256];
        let iv = self.seed(&pk[..128]);
        // R is the signature randomizer. Both hashes use exactly that
        // opening. The pure-mode context is empty and MGF1's counter is zero.
        let mut input = vec![Bit::Private; 128];
        input.extend(pk);
        input.extend(fixed(0, 16));
        input.extend(&public[256..]);
        let mut randomizer = wires(Port(HASH, self.row, MSG), 128);
        swap_words(&mut randomizer);
        let h = self.hash(None, input);
        randomizer.extend(&pk[..128]);
        randomizer.extend(h);
        randomizer.extend(fixed(0, 32));
        let d = self.hash(None, randomizer);
        let mut tree = be_bytes(&d[168..224], 7);
        tree.truncate(54);
        let mut leaf = be_bytes(&d[224..240], 2);
        leaf.truncate(9);
        let th = |c: &mut Self,
                  layer: u8,
                  tree: &[Bit],
                  typ: u8,
                  k: &[Bit],
                  x: u32,
                  y: &[Bit],
                  msg: Bits| {
            let mut data = fixed(layer.into(), 8);
            data.extend(be_bytes(tree, 8));
            data.extend(fixed(typ.into(), 8));
            data.extend(be_bytes(k, 4));
            data.extend(be_bytes(&fixed(x.into(), 32), 4));
            data.extend(be_bytes(y, 4));
            data.extend(msg);
            let mut out = c.hash(Some(iv), data);
            out.truncate(128);
            out
        };
        let mut roots = vec![];
        for j in 0..14 {
            // FORS reads 12-bit indices in big-endian bit order.
            let mut pos: Bits = (j * 12..j * 12 + 12).rev().map(|i| d[i ^ 7]).collect();
            pos.extend(fixed(j as u64, 4));
            let v = th(self, 0, &tree, 3, &leaf, 0, &pos, vec![Bit::Private; 128]);
            roots.extend(self.merkle(v, iv, &pos, 0, Some((&tree, &leaf))));
        }
        let mut v = th(self, 0, &tree, 4, &leaf, 0, &[], roots);
        for layer in 0..7 {
            let digits = digit_base(true, layer);
            self.bind(Port(PUBLIC, 0, digits), &v);
            let mut ends = vec![];
            let base = (layer * 35 * 5) as u32;
            self.links
                .push(WireLink::Copy(iv, Port(WOTS, base, WOTS_KEY), 256));
            let mut addr = tree.clone();
            addr.resize(54, Bit::Fixed(false));
            addr.extend(&leaf);
            self.bind(Port(WOTS, base, WOTS_ADDR), &addr);
            for chain in 0..35 {
                for part in 0..5 {
                    let row = base + (chain * 5 + part) as u32;
                    let port = |w| Port(WOTS, row, w);
                    self.links.push(WireLink::Pin(
                        port(WOTS_TAG),
                        21,
                        wots_tag(layer, chain, part * 3),
                    ));
                    let flags = digits + 140 + (15 * chain + 3 * part) as u32;
                    self.links
                        .push(WireLink::Copy(Port(PUBLIC, 0, flags), port(WOTS_ACTIVE), 3));
                    if part == 4 {
                        ends.extend(self.node(port(WOTS_OUT)));
                    }
                }
            }
            v = th(self, layer as u8, &tree, 1, &leaf, 0, &[], ends);
            v = self.merkle(v, iv, &leaf, layer, Some((&tree, &[])));
            if layer < 6 {
                leaf = tree.drain(..9).collect();
            }
        }
        v
    }

    fn lean(&mut self, public: &[Bit]) -> Bits {
        let seed = &public[..128];
        let mut msg = public[256..512].to_vec();
        let iv = self.sha.then(|| self.seed(seed));
        let key = iv.unwrap_or(Port(PUBLIC, 0, 2));
        for layer in 0..2 {
            let e = &public[512 + 16 * layer..];
            let th = |c: &mut Self, tag: u64, m: Bits| {
                let mut data = if c.sha { vec![] } else { seed.to_vec() };
                let mut addr = e.to_vec();
                addr.resize(55, Bit::Fixed(false));
                addr.extend(fixed(layer as u64, 1));
                addr.extend(fixed(tag, 8));
                addr.extend(fixed(0, 64));
                data.extend(addr);
                data.extend(m);
                let mut out = c.hash(iv, data);
                out.truncate(128);
                out
            };
            msg.extend([Bit::Private; 128]); // rho
            let d = th(self, 12, msg);
            let digits = digit_base(false, layer);
            self.bind(Port(PUBLIC, 0, digits), &d);
            let mut ends = vec![];
            for j in 0..58 {
                let row = (layer * 58 + j) as u32;
                self.links.push(WireLink::Copy(
                    Port(PUBLIC, 0, digits + 2 * j as u32),
                    Port(BEGIN, row, STAGE),
                    2,
                ));
                ends.extend(self.node(Port(END, row, STAGE)));
            }
            let base = (layer * ACTIVE) as u32;
            self.links.push(WireLink::Copy(
                key,
                Port(STEP, base, STEP_KEY),
                key_bits(self.sha) as u16,
            ));
            let mut index = e.to_vec();
            index.resize(32, Bit::Fixed(false));
            self.bind(Port(STEP, base, STEP_KEY + key_bits(self.sha)), &index);
            msg = th(self, 2, ends);
            msg = self.merkle(msg, key, e, layer, None);
        }
        msg
    }
}

// Keep each digest and its codeword in the public record's row. The
// computed root can then be tied directly to the public key.
fn digit_base(slh: bool, layer: usize) -> u32 {
    if slh {
        514 + layer as u32 * 665
    } else {
        546 + layer as u32 * 128
    }
}

fn statement_table(slh: bool) -> TableSpec {
    let mut t = if slh {
        public_table("slh_record", 512, 7 * 665)
    } else {
        public_table("lean_record", 544, 2 * 128)
    };
    for layer in 0..if slh { 7 } else { 2 } {
        let start = digit_base(slh, layer);
        if !slh {
            let mut sum: Vec<_> = (0..116).map(|i| (start + i, 1 << (i % 2))).collect();
            sum.push((1, -106));
            linear(&mut t, sum);
            linear(&mut t, (116..128).map(|i| (start + i, 1)));
            continue;
        }
        // High-low message nibbles followed by the big-endian checksum.
        // A monotone string with 15-d ones is exactly [step >= d].
        let mut checksum = vec![(1, -15, 5)];
        for i in 0..35 {
            let base = if i < 32 {
                start + 4 * (i ^ 1)
            } else {
                start + 128 + (34 - i) * 4
            };
            let mut count = vec![(1, -15)];
            for bit in 0..4 {
                count.push((base + bit, 1 << bit));
                let shift = if i < 32 {
                    bit
                } else {
                    base + bit - start - 128
                };
                checksum.push((base + bit, 1, shift as u8));
            }
            for j in 0..15 {
                let active = start + 140 + i * 15 + j;
                count.push((active, 1));
                if j != 0 {
                    t.constraints
                        .push(SparseRow::affine_bit(vec![(active, 1), (active - 1, -1)]));
                }
            }
            linear(&mut t, count);
        }
        t.constraints.push(SparseRow::weighted(checksum));
    }
    t
}

// A leanXMSS chain starts at its digest digit and ends at 3. Hotwire
// orders the transitions by a private clock. A live state includes the
// record, layer and chain, so a step cannot migrate between openings.
// Outside a chain the state is zero. The leading bit distinguishes a
// live all-zero node at index zero from the idle state.
const CHAIN: u32 = 2;
const GROUP: u32 = CHAIN + 6;
const STAGE: u32 = GROUP + 12;
const VALUE: u32 = STAGE + 2;

fn write_node(r: &mut Row, sha: bool, mut node: Node) {
    if sha {
        for word in node.chunks_exact_mut(4) {
            word.reverse();
        }
    }
    r.bytes(&node);
}

fn lean_chain_tables(
    w: &mut Witness,
    sha: bool,
    n: usize,
    aux: &Arc<Vec<Auxiliary>>,
    hw: &mut HotwireLinkSpec,
) {
    let groups = 2 * n;
    let total = groups * CYCLES;
    let bits = total.next_power_of_two().ilog2();
    for id in [BEGIN, STEP, END] {
        let (name, per, clock) = match id {
            BEGIN => ("lean_begin", 58, VALUE + 128),
            STEP => ("lean_step", ACTIVE, STEP_KEY + key_bits(sha) + 32),
            _ => ("lean_end", 58, STAGE + 128),
        };
        let mut t = table(name, clock - 2 + 3 * bits);
        let ptr = pointer(&mut t, clock, bits as u8);
        // Prove clock < total, even if a receipt supplies extra rows.
        // Coverage and the last referenced row then fix all three counts.
        let mut limit = vec![];
        for i in 0..bits {
            let c = ptr[i as usize / 2];
            for j in 0..1 << c.log_width {
                if j >> (i % 2) & 1 != 0 {
                    limit.push((c.base_wire + j, 1, i as u8));
                }
            }
            limit.push((clock + 2 * bits + i, 1, i as u8));
            if (total - 1) >> i & 1 != 0 {
                limit.push((1, -1, i as u8));
            }
        }
        t.constraints.push(SparseRow::weighted(limit));
        let mut state = vec![1];
        state.extend(CHAIN..STAGE);
        if id == END {
            state.extend([1, 1]);
            state.extend(STAGE..STAGE + 128);
        } else {
            state.extend(STAGE..VALUE + 128);
        }
        let idle = vec![0; state.len()];
        let (before, after) = match id {
            BEGIN => (idle, state),
            END => (state, idle),
            _ => {
                let next = VALUE + 128;
                // No wrap from 3 to 0. The incoming step bits also
                // supply the domain tag of this exact compression.
                linear(
                    &mut t,
                    [
                        (STAGE, 1),
                        (STAGE + 1, 2),
                        (1, 1),
                        (next, -1),
                        (next + 1, -2),
                    ],
                );
                let mut after = vec![1];
                after.extend(CHAIN..STAGE);
                after.extend(next..next + 2);
                let output;
                (t, output) = lean_step(t, sha);
                after.extend(output..output + 128);
                (state, after)
            }
        };
        hw.regions.push((id, ptr.clone(), before, after));
        if id == BEGIN {
            for chunk in ptr {
                hw.bindings
                    .push(WireLink::Pin(Port(id, 0, chunk.base_wire), 1, 1));
            }
        }
        // Group IDs are constant across a layer. Pin the chain number
        // across all layers and copy both fields to the matching end.
        if id == END {
            copy_rows(
                &mut hw.bindings,
                Port(BEGIN, 0, CHAIN),
                Port(END, 0, CHAIN),
                18,
                groups * per,
                1,
            );
        } else {
            for group in 0..groups {
                hw.bindings.push(WireLink::PinStride(
                    Port(id, (group * per) as u32, GROUP),
                    12,
                    group as u64,
                    per as u16,
                    1,
                ));
            }
            if id == BEGIN {
                for j in 0..58 {
                    hw.bindings.push(WireLink::PinStride(
                        Port(BEGIN, j, CHAIN),
                        6,
                        j as u64,
                        groups as u16,
                        58,
                    ));
                }
            }
        }
        let idx = record_rows(w, t, groups * per, None, aux, move |aux, i, r| {
            let group = i / per;
            let record = &aux[group / 2];
            let j = i % per;
            let time = if id == STEP {
                let s = &record.steps[i % (2 * per)];
                r.put(s.chain.into(), 6);
                r.put(group as u64, 12);
                r.put(s.stage.into(), 2);
                write_node(r, sha, s.input);
                r.put(u64::from(s.stage + 1), 2);
                write_key(r, record, sha);
                r.put((record.index >> (16 * (group % 2))).into(), 32);
                s.clock
            } else {
                let c = &record.chains[i % (2 * per)];
                r.put(j as u64, 6);
                r.put(group as u64, 12);
                if id == BEGIN {
                    r.put(c.digit.into(), 2);
                    write_node(r, sha, c.start);
                    c.clock
                } else {
                    write_node(r, sha, c.end);
                    c.clock + 4 - c.digit as usize
                }
            } + (group / 2) * 2 * CYCLES;
            r.pointer(time as u64, bits as u8);
            r.put((total - 1 - time) as u64, bits as usize);
        });
        assert_eq!(id, idx);
    }
}

// The stream lengths give the physical row pitch of each fixed-size
// record. Apply only to bindings whose shape and constants repeat.
fn repeat_links(links: &mut [WireLink], n: usize, w: &Witness) {
    if n == 1 {
        return;
    }
    let count = u16::try_from(n).expect("signature batch limit");
    let step = |Port(t, _, _): Port| {
        let rows = w.streams[t as usize].total_rows();
        assert!(rows.is_multiple_of(n as u64));
        u32::try_from(rows / n as u64).expect("signature table stride")
    };
    for link in links {
        *link = match *link {
            WireLink::Copy(a, b, len) => WireLink::CopyStride(a, b, len, count, step(a), step(b)),
            WireLink::Pin(a, len, x) => WireLink::PinStride(a, len, x, count, step(a)),
            _ => unreachable!("expected a fixed signature link"),
        };
    }
}

fn write_key(r: &mut Row, record: &Auxiliary, sha: bool) {
    for &word in &record.key[..if sha { 8 } else { 4 }] {
        r.put(word.into(), 32);
    }
}

// Keep a single zeroizing record set for all tables. Inputs::fill_batch
// transposes only the requested interval, including unaligned replays.
// Public-only relation construction never invokes the writer.
fn record_rows<T: Send + Sync + 'static>(
    w: &mut Witness,
    t: TableSpec,
    rows: usize,
    public: Option<Vec<u8>>,
    records: &Arc<Vec<T>>,
    emit: impl Fn(&[T], usize, &mut Row) + Send + Sync + 'static,
) -> u16 {
    let records = Arc::clone(records);
    w.output_table(t, rows, public, 1, move |i, r| emit(&records, i, r))
}

fn write_digits(r: &mut Row, aux: &Auxiliary, slh: bool) {
    for &digest in &aux.digests {
        r.bytes(&digest);
        if slh {
            let digits = slh_digits(digest);
            for &d in digits[32..].iter().rev() {
                r.put(d.into(), 4);
            }
            for d in digits {
                r.put((0x7fff << d) & 0x7fff, 15);
            }
        }
    }
}

fn link_tree(w: &mut Witness, hash: Hash, public: Vec<u8>, aux: Vec<Auxiliary>, slh: bool) {
    let n = public.len() / if slh { 64 } else { 68 };
    assert!(aux.is_empty() || aux.len() == n);
    let aux = Arc::new(aux);
    let sha = hash == Hash::Sha256;
    let mut plan = Wiring {
        sha,
        row: 0,
        path: 0,
        links: vec![],
        previous: vec![],
    };
    let t = statement_table(slh);
    let inputs = wires(Port(PUBLIC, 0, 2), t.public_ties as usize);
    let root = if slh {
        plan.slh(&inputs)
    } else {
        plan.lean(&inputs)
    };
    plan.bind(Port(PUBLIC, 0, 130), &root);
    assert_eq!(plan.row as u64 * n as u64, w.streams[0].total_rows());

    let mut hw = HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: Vec::with_capacity(plan.links.len() + if slh { 18 } else { 4 * n + 80 }),
    };
    let id = record_rows(w, t, n, Some(public), &aux, move |aux, i, r| {
        write_digits(r, &aux[i], slh);
    });
    assert_eq!(id, PUBLIC);

    let layout = PathLayout::new(slh, sha);
    let per = plan.path as usize;
    let path = layout.table();
    let id = record_rows(w, path, n * per, None, &aux, move |aux, i, r| {
        let record = &aux[i / per];
        let start = (i % per) * layout.levels;
        let pairs = &record.pairs[start..][..layout.levels];
        for (pair, _) in pairs {
            write_node(r, sha, node(pair));
            write_node(r, sha, node(&pair[16..]));
        }
        write_key(r, record, sha);
        let (layer, fors, height) = if slh {
            let fors = start < 14 * 12;
            let (layer, height) = if fors {
                (0, start % 12)
            } else {
                let pos = start - 14 * 12;
                (pos / 9, pos % 9)
            };
            let (tree, leaf) = record.addresses[layer];
            r.put(pairs[0].1.into(), 16);
            r.put(tree, 54);
            r.put(if fors { leaf.into() } else { 0 }, 9);
            (layer, fors, height)
        } else {
            r.put(pairs[0].1.into(), 32);
            (start / 16, false, start % 16)
        };
        r.put(
            layout.code(layer, fors, height + 1),
            (layout.child - layout.tag) as usize,
        );
    });
    assert_eq!(id, PATH);
    if slh {
        let t = wots_table();
        let id = record_rows(w, t, n * WOTS_ROWS, None, &aux, move |aux, i, r| {
            let record = &aux[i / WOTS_ROWS];
            let j = i % WOTS_ROWS;
            let layer = j / (35 * 5);
            let (start, flags) = record.wots[j];
            let (tree, leaf) = record.addresses[layer];
            write_node(r, true, start);
            write_key(r, record, true);
            r.put(tree, 54);
            r.put(leaf.into(), 9);
            r.put(wots_tag(layer, j / 5 % 35, j % 5 * 3), 21);
            r.put(flags.into(), 3);
        });
        assert_eq!(id, WOTS);
        // The key and address repeat every layer. The four handoffs
        // repeat every chain, including across layer and record boundaries.
        for row in 1..175 {
            copy_rows(
                &mut hw.bindings,
                Port(WOTS, 0, WOTS_KEY),
                Port(WOTS, row, WOTS_KEY),
                256 + 63,
                n * 7,
                175,
            );
        }
        for part in 1..5 {
            copy_rows(
                &mut hw.bindings,
                Port(WOTS, part - 1, WOTS_OUT),
                Port(WOTS, part, 2),
                128,
                n * 7 * 35,
                5,
            );
        }
    } else {
        lean_chain_tables(w, sha, n, &aux, &mut hw);
        for row in 1..ACTIVE as u32 {
            copy_rows(
                &mut hw.bindings,
                Port(STEP, 0, STEP_KEY),
                Port(STEP, row, STEP_KEY),
                (key_bits(sha) + 32) as u16,
                2 * n,
                ACTIVE as u32,
            );
        }
    }
    // Relocate the fixed template by the per-record row pitches.
    let mut template = HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: plan.links,
    };
    template.coalesce_bindings();
    repeat_links(&mut template.bindings, n, w);
    hw.bindings.extend(template.bindings);
    w.srel.hotwire = Some(hw);
}

use crate::solana_slot::crypto::standalone;
pub use standalone::{
    bls12_381_quorum, bls12_381_quorum_relation, ed25519_batch, ed25519_relation,
};

pub fn batch(profile: &str, input: Option<&Path>, count: Option<usize>) -> Result<Witness> {
    if profile == "ed25519" {
        let Some(path) = input else {
            return ed25519_batch(&standalone::generate_ed25519(count.unwrap_or(1))?);
        };
        let data = read_batch(path, 1024 * 128)?;
        let n = count.unwrap_or(data.len() / 128);
        if !data.len().is_multiple_of(128) || n > data.len() / 128 {
            return Err("unexpected Ed25519 count or record length".into());
        }
        return ed25519_batch(&data[..128 * n]);
    }
    if profile == "bls12-381-quorum" {
        if count.unwrap_or(1) != 1 {
            return Err("expected one BLS12-381 quorum certificate".into());
        }
        return match input {
            Some(path) => bls12_381_quorum(&read_batch(path, 220)?),
            None => bls12_381_quorum(standalone::CERTIFICATE),
        };
    }
    if profile == "lamport-blake3" {
        let n = count.unwrap_or(2);
        if input.is_some() || !(1..=1024).contains(&n) {
            return Err("lamport-blake3 generates 1..=1024 single-byte signatures locally".into());
        }
        let messages: Vec<_> = (0..n).map(|i| (i as u8).wrapping_add(42)).collect();
        return hashes::lamport(&messages);
    }
    if profile == "ml-dsa-44" {
        return ml::batch(input, count.unwrap_or(1024));
    }
    if profile == shake_slh::NAME && input.is_none() {
        let n = count.unwrap_or(1);
        return tree_batch(profile, &shake_slh::generate(n)?, Some(n));
    }
    let (stride, capacity, _, _) = tree_shape(profile)?;
    let path = input.ok_or("supply --input BATCH or --input DIRECTORY")?;
    let path = if path.is_dir() {
        path.join(format!("{profile}.batch"))
    } else {
        path.to_owned()
    };
    let data = read_batch(&path, stride * capacity)?;
    tree_batch(profile, &data, count)
}

fn tree_shape(profile: &str) -> Result<(usize, usize, usize, Hash)> {
    Ok(match profile {
        "slh-dsa-64" => (7920, 64, 93, Hash::Sha256),
        shake_slh::NAME => (7920, shake_slh::MAX, shake_slh::ROWS, Hash::Keccak),
        "leanxmss-sha256" => (2468, 1408, 34, Hash::Sha256),
        "leanxmss-blake3" => (2468, 1408, 33, Hash::Blake3),
        _ => return Err("unknown signature suite".into()),
    })
}

/// Rebuild the verifier key and dense statement from the relying party's
/// public records. Each is pk (32 bytes), message (32 bytes), and for
/// leanXMSS only, a little-endian u32 leaf index.
pub fn tree_relation(profile: &str, public_records: &[u8]) -> Result<(SrelBundle, Vec<u8>)> {
    let (_, capacity, per, hash) = tree_shape(profile)?;
    let slh = matches!(profile, "slh-dsa-64" | shake_slh::NAME);
    let stride = if slh { 64 } else { 68 };
    let n = public_records.len() / stride;
    if !(1..=capacity).contains(&n) || public_records.len() != n * stride {
        return Err("invalid public signature batch shape".into());
    }
    if hash == Hash::Keccak {
        let w = shake_slh::assemble(public_records.to_vec(), vec![]);
        return Ok((w.srel, w.statement));
    }
    let mut w = Witness::new(profile, &[]);
    let spec = hashes::tree_compression(hash)?;
    w.packed(spec, n * per, |_| unreachable!("relation has no witness"));
    link_tree(&mut w, hash, public_records.to_vec(), vec![], slh);
    Ok((w.srel, w.statement))
}

fn tree_batch(profile: &str, data: &[u8], count: Option<usize>) -> Result<Witness> {
    let (stride, capacity, per, hash) = tree_shape(profile)?;
    let count = count.or_else(|| (hash == Hash::Keccak).then_some(data.len() / stride));
    let n = count.unwrap_or(capacity);
    if n == 0
        || n > capacity
        || data.len() % stride != 0
        || data.len() / stride < n
        || data.len() / stride > capacity
        || count.is_none() && data.len() != capacity * stride
    {
        return Err("unexpected signature count or record length".into());
    }
    let slh_profile = matches!(profile, "slh-dsa-64" | shake_slh::NAME);
    let public_len = if slh_profile { 64 } else { 68 };
    let data = &data[..n * stride];
    let mut public = Vec::with_capacity(n * public_len);
    for rec in data.chunks_exact(stride) {
        public.extend_from_slice(&rec[..public_len]);
    }
    if hash == Hash::Keccak {
        let records = data
            .par_chunks_exact(stride)
            .map(shake_slh::record)
            .collect::<Result<_>>()?;
        return Ok(shake_slh::assemble(public, records));
    }
    let pad = Block::new(IV, &[0; 64], if hash == Hash::Blake3 { 11 } else { 0 });
    let mut rows = Zeroizing::new(vec![pad; n * per]);
    let mut aux: Vec<_> = (0..n)
        .map(|_| Auxiliary {
            pairs: Vec::with_capacity(if slh_profile { 14 * 12 + 7 * 9 } else { 32 }),
            wots: Vec::with_capacity(if slh_profile { WOTS_ROWS } else { 0 }),
            digests: Vec::with_capacity(if slh_profile { 7 } else { 2 }),
            chains: Vec::with_capacity(if slh_profile { 0 } else { 2 * 58 }),
            steps: Vec::with_capacity(if slh_profile { 0 } else { 2 * ACTIVE }),
            ..Auxiliary::default()
        })
        .collect();
    data.par_chunks_exact(stride)
        .zip(rows.par_chunks_exact_mut(per))
        .zip(aux.par_iter_mut())
        .try_for_each(|((rec, rows), aux)| -> Result<()> {
            let mut trace = Trace {
                rows,
                written: 0,
                aux,
            };
            let actual = if slh_profile {
                slh(&mut trace, rec)
            } else {
                lean(&mut trace, hash == Hash::Sha256, rec)?
            };
            assert_eq!(trace.written, per);
            if actual != node(&rec[16..32]) {
                return Err("signature root mismatch".into());
            }
            Ok(())
        })?;
    let mut w = Witness::new(profile, &[]);
    let spec = hashes::tree_compression(hash)?;
    let fields = if hash == Hash::Blake3 { 26 } else { 24 };
    assert_eq!(spec.num_hints as usize, fields * 32);
    w.table(spec, rows.len(), move |i, out| {
        for field in 0..fields {
            out.put(rows[i].field(field).into(), 32);
        }
    });
    link_tree(&mut w, hash, public, aux, slh_profile);
    Ok(w)
}

mod ml;
pub use ml::{ml_dsa44_preprocess, ml_dsa44_relation};

#[cfg(test)]
mod signature_tests;

#[cfg(test)]
pub(crate) use tests::evaluate_rows;

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic test records with constant private nodes. The lean
    // nonces are the first little-endian counters satisfying each codeword.
    fn fixture(profile: &str) -> Vec<u8> {
        let slh_profile = profile == "slh-dsa-64";
        let mut rec = vec![0x77; if slh_profile { 7920 } else { 2468 }];
        rec[..16].fill(0xa5);
        rec[32..64].fill(0x42);
        if !slh_profile {
            let (nonces, root) = if profile == "leanxmss-sha256" {
                (
                    [54858u128, 335599],
                    [
                        255, 96, 103, 155, 221, 196, 58, 214, 118, 187, 70, 50, 166, 6, 33, 41,
                    ],
                )
            } else {
                (
                    [416194, 2495814],
                    [
                        174, 215, 110, 29, 199, 98, 215, 175, 6, 8, 57, 43, 89, 252, 86, 160,
                    ],
                )
            };
            rec[16..32].copy_from_slice(&root);
            rec[64..68].copy_from_slice(&0x89abcdefu32.to_le_bytes());
            for (i, nonce) in nonces.into_iter().enumerate() {
                rec[68 + i * 1200..][..16].copy_from_slice(&nonce.to_le_bytes());
            }
            return rec;
        }

        // Top XMSS tree with all chain starts equal to [0x77; 16].
        // This fixed R and key select leaf 379. Only the last WOTS
        // signature depends on the lower six layers' output.
        use sha2::{Digest, Sha256};
        rec[16..32].copy_from_slice(&0xc9d0e8db940a5503b22f7139fb72732eu128.to_be_bytes());
        rec[64..80].fill(0x55);
        let mut blocks = vec![Block::new(IV, &[0; 64], 0); 93];
        let mut aux = Auxiliary::default();
        slh(
            &mut Trace {
                rows: &mut blocks,
                written: 0,
                aux: &mut aux,
            },
            &rec,
        );
        let top = &mut rec[7920 - 44 * 16..];
        for (i, d) in slh_digits(aux.digests[6]).into_iter().enumerate() {
            let value = &mut top[16 * i..][..16];
            for s in 0..u32::from(d) {
                let digest = Sha256::new()
                    .chain_update([0xa5; 16])
                    .chain_update([0; 48])
                    .chain_update([6])
                    .chain_update([0; 9])
                    .chain_update(379u32.to_be_bytes())
                    .chain_update((i as u32).to_be_bytes())
                    .chain_update(s.to_be_bytes())
                    .chain_update(&*value)
                    .finalize();
                value.copy_from_slice(&digest[..16]);
            }
        }
        for (dst, sibling) in top[35 * 16..].chunks_exact_mut(16).zip([
            0x8eddfcf4f63fb0faa2358c274fefb8adu128,
            0x710369bfc91936073d798c5c252ec204,
            0x0f50f3539f7dddd7fbafec25e64823de,
            0xdebeacf200331629c8ece0a080048a8d,
            0x2d0971e72391303189d9dd3ab77c631e,
            0x3d5b20706b62643fd4426f3dc34f9b95,
            0x77e49adbd49b3bfd6f050cff603c050a,
            0x1ba35c810d40d6546c86a06477398d7d,
            0x948c5f20e0e7b5475914c87005ac6aca,
        ]) {
            dst.copy_from_slice(&sibling.to_be_bytes());
        }
        rec
    }

    // An SLH-DSA-SHA2-128s signature made by another implementation, on a
    // key pair published by NIST. The header of the file gives its origin.
    const SLH_KAT: &str = include_str!("../fixtures/pq/slh-dsa-sha2-128s.kat");
    const SLH_KAT_FILE_SHA256: &str =
        "b1d87c90c3721adf27540b1534a9e0426fa1221b0b7b6c013b976dcee5620513";

    fn slh_kat_record() -> Vec<u8> {
        use sha2::{Digest, Sha256};
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(
            hex(&Sha256::digest(SLH_KAT.as_bytes())),
            SLH_KAT_FILE_SHA256,
            "the known-answer file changed"
        );
        let digits: String = SLH_KAT.lines().filter(|l| !l.starts_with('#')).collect();
        let record: Vec<u8> = (0..digits.len() / 2)
            .map(|i| u8::from_str_radix(&digits[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        assert_eq!(record.len(), 7920);
        record
    }

    #[test]
    fn strided_tree_template() -> Result<()> {
        let record = fixture("slh-dsa-64");
        let one = tree_batch("slh-dsa-64", &record, Some(1))?;
        let three = tree_batch("slh-dsa-64", &record.repeat(3), Some(3))?;
        let template = &one.srel.hotwire.as_ref().unwrap().bindings;
        let packed = &three.srel.hotwire.as_ref().unwrap().bindings;
        assert_eq!(packed.len(), template.len());
        assert_eq!(
            packed
                .iter()
                .filter(|run| run.repetitions() == 3 * 7 * 35)
                .count(),
            4
        );
        for (&run, &single) in packed.iter().zip(template) {
            let per = single.repetitions();
            assert_eq!(run.repetitions(), 3 * per);
            for j in 0..per {
                let at =
                    |Port(t, r, w)| Port(t, r + 2 * one.streams[t as usize].total_rows() as u32, w);
                let first = single.instance(j).unwrap();
                let last = match first {
                    WireLink::Copy(a, b, n) => WireLink::Copy(at(a), at(b), n),
                    WireLink::Pin(a, n, x) => WireLink::Pin(at(a), n, x),
                    _ => unreachable!(),
                };
                assert_eq!(run.instance(j), Some(first));
                assert_eq!(run.instance(2 * per + j), Some(last));
            }
        }
        Ok(())
    }

    #[test]
    fn slh_known_answer_and_lean_chaining() -> Result<()> {
        let record = slh_kat_record();
        let w = tree_batch("slh-dsa-64", &record, Some(1))?;
        assert_eq!(w.statement[..64], record[..64]);
        check_chain(&w, false);
        // Two records exercise both within-layer and across-record strides.
        for profile in ["leanxmss-blake3", "leanxmss-sha256"] {
            let records = fixture(profile).repeat(2);
            check_chain(&tree_batch(profile, &records, Some(2))?, false);
        }
        for (byte, part) in [
            (3, "PK.seed"),
            (20, "PK.root"),
            (40, "message"),
            (64, "R"),
            (64 + 16, "first FORS secret"),
            (64 + 16 + 16 * 5 + 7, "FORS authentication path"),
            (64 + 16 + 2912 + 9, "first WOTS chain"),
            (64 + 16 + 2912 + 35 * 16, "first XMSS authentication path"),
            (7919, "last XMSS authentication path"),
        ] {
            let mut changed = record.clone();
            changed[byte] ^= 1;
            match tree_batch("slh-dsa-64", &changed, Some(1)) {
                Err(e) => assert_eq!(e.to_string(), "signature root mismatch", "{part}"),
                Ok(_) => panic!("accepted a record with a changed {part}"),
            }
        }
        Ok(())
    }

    // One signature through the real prover and verifier. The receipt of
    // the honest witness verifies. A receipt whose claim names another
    // public-key bit, or another message bit, than the public row holds is
    // rejected by the public tie of that wire: the witness is a valid
    // signature, presented for a key or message it does not sign.
    fn receipts(w: &Witness) {
        let width = w.srel.tables[PUBLIC as usize].public_ties as usize / 8;
        let (key, statement) = tree_relation(&w.srel.name, &w.statement[..width]).unwrap();
        assert!(key == w.srel);
        assert_eq!(statement, w.statement);
        let (key_bit, message_bit) = (128 + 77, 256);
        crate::reprove::assert_public_ties_bind(
            &w.srel,
            &w.statement,
            &w.streams(),
            &[key_bit, message_bit],
        );
    }

    #[test]
    fn appended_record_rejected_by_key() -> Result<()> {
        use spliff_core::{PrivacyMode, SpliffProof};
        use spliff_verify::{links::fold::Layout, VerifierKey};

        let id = PUBLIC as usize;
        for (profile, record, stride) in [
            ("leanxmss-blake3", fixture("leanxmss-blake3"), 68usize),
            ("slh-dsa-64", slh_kat_record(), 64usize),
        ] {
            let w = tree_batch(profile, &record, Some(1))?;
            let (key, statement) = tree_relation(profile, &record[..stride])?;
            let vk = VerifierKey::from_srel(key);
            let proof = spliff_prover::try_prove_relation(
                &spliff_cpu::CpuEngine::new(),
                &w.srel,
                &w.statement,
                &w.streams(),
                PrivacyMode::ZkConstantTime,
            )
            .unwrap();
            assert!(vk.verify(&statement, &proof), "{profile}");

            // A second, different message with the same private digits still
            // satisfies every local equation of the record table.
            let mut row = crate::tests::check_row(&w, id, 0);
            row[2 + 256] ^= true;
            assert!(w.srel.tables[id].check_assignment(&row), "{profile}");
            let mut extra = statement[..stride].to_vec();
            extra[32] ^= 1;
            let mut claimed = statement.clone();
            claimed.splice(stride..stride, extra);
            let mut receipt = SpliffProof::from_bytes(&proof).unwrap();
            receipt.tables[id].active_rows = 2;
            let offset = claimed.len() - 8 * (receipt.tables.len() - id);
            claimed[offset..offset + 8].copy_from_slice(&2u64.to_le_bytes());
            receipt.statement_digest = *blake3::hash(&claimed).as_bytes();
            let counts: Vec<_> = receipt.tables.iter().map(|t| t.active_rows as usize).collect();
            assert!(vk.srel.check_row_counts(&counts).is_none(), "{profile}");
            assert!(Layout::for_folded(&vk.srel, counts, &claimed, false).is_none(), "{profile}");
            assert!(!vk.verify(&claimed, &receipt.to_bytes()), "{profile}");
        }
        Ok(())
    }

    #[test]
    fn slh_known_answer_receipts() -> Result<()> {
        receipts(&tree_batch("slh-dsa-64", &slh_kat_record(), Some(1))?);
        Ok(())
    }

    #[test]
    fn lean_receipts() -> Result<()> {
        for profile in ["leanxmss-blake3", "leanxmss-sha256"] {
            receipts(&tree_batch(profile, &fixture(profile), Some(1))?);
        }
        Ok(())
    }

    #[test]
    fn slh_chaining() -> Result<()> {
        let profile = "slh-dsa-64";
        check_chain(&tree_batch(profile, &fixture(profile), Some(1))?, false);
        Ok(())
    }

    // Evaluate each table independently, then check the decoded fixed
    // links and ordered states on the resulting assignments.
    type Rows = Vec<Vec<Vec<bool>>>;

    pub(super) fn linked(s: &SrelBundle, rows: &Rows) -> bool {
        let hw = s.hotwire.as_ref().unwrap();
        let get = |Port(t, r, w): Port, n: usize| &rows[t as usize][r as usize][w as usize..][..n];
        for binding in hw
            .bindings
            .iter()
            .flat_map(|&b| (0..b.repetitions()).map(move |i| b.instance(i).unwrap()))
        {
            let ok = match binding {
                WireLink::Copy(a, b, n) => get(a, n.into()) == get(b, n.into()),
                WireLink::Xor { .. } => sponge::xor_holds(binding, rows),
                WireLink::Pin(a, n, v) => get(a, n.into())
                    .iter()
                    .enumerate()
                    .all(|(j, &b)| b == (v >> j & 1 == 1)),
                _ => unreachable!(),
            };
            if !ok {
                return false;
            }
        }
        let mut order = vec![];
        for (id, ptr, start, end) in &hw.regions {
            for row in &rows[*id as usize] {
                let time = ptr.iter().rev().fold(0, |v, c| {
                    let digit = row[c.base_wire as usize..][..1 << c.log_width]
                        .iter()
                        .position(|&x| x)
                        .unwrap();
                    (v << c.log_width) | digit
                });
                let read = |w: &[u32]| w.iter().map(|&i| row[i as usize]).collect::<Vec<_>>();
                order.push((time, read(start), read(end)));
            }
        }
        order.sort_unstable_by_key(|r| r.0);
        order.iter().enumerate().all(|(i, r)| i == r.0)
            && order.windows(2).all(|pair| pair[0].2 == pair[1].1)
    }

    // Replace one row at the stream boundary. The prover re-evaluates
    // all forward wires, so a changed input still has a valid digest.
    struct Replace<'a> {
        table: usize,
        row: usize,
        original: &'a dyn TableInputStream,
        public: Vec<u32>,
        hints: Vec<u32>,
    }

    impl<'a> Replace<'a> {
        fn new(w: &'a Witness, id: u16, row: usize) -> Self {
            let table = id as usize;
            let original = w.streams[table].as_ref();
            let spec = &w.srel.tables[table];
            let mut public = vec![0; spec.public_ties.div_ceil(32) as usize];
            let mut hints = vec![0; spec.num_hints as usize];
            original.fill_batch(row as u64, 1, &mut public, &mut hints);
            Self {
                table,
                row,
                original,
                public,
                hints,
            }
        }
    }

    impl TableInputStream for Replace<'_> {
        fn total_rows(&self) -> u64 {
            self.original.total_rows()
        }
        fn fill_batch(&self, start: u64, count: usize, p: &mut [u32], h: &mut [u32]) {
            self.original.fill_batch(start, count, p, h);
            let lane = self.row.wrapping_sub(start as usize);
            if lane < count {
                let pw = self.public.len();
                p[lane * pw..][..pw].copy_from_slice(&self.public);
                for (i, &b) in self.hints.iter().enumerate() {
                    let word = &mut h[i * count.div_ceil(32) + lane / 32];
                    let shift = lane % 32;
                    *word = (*word & !(1 << shift)) | (b << shift);
                }
            }
        }
    }

    #[test]
    fn ed25519_forged_scalar() -> Result<()> {
        use spliff_prover::ProveError;
        let data = standalone::generate_ed25519(1)?;
        let w = ed25519_batch(&data)?;
        let (key, statement) = ed25519_relation(&data[..64])?;
        let vk = spliff_verify::VerifierKey::from_srel(key);
        let id = w
            .srel
            .tables
            .iter()
            .position(|t| t.name == "ed25519_message")
            .unwrap();
        // Bypass the builder's early rejection. S remains canonical and
        // SHA-512 still hashes the original R, A and message.
        let mut changed = Replace::new(&w, id as u16, 0);
        changed.hints[256] ^= 1;
        let mut streams = w.streams();
        streams[id] = &changed;
        match spliff_prover::try_prove_relation(
            &spliff_cpu::composite::CompositeEngine::new(4),
            &w.srel,
            &statement,
            &streams,
            spliff_core::PrivacyMode::ZkConstantTime,
        ) {
            Ok(proof) => assert!(!vk.verify(&statement, &proof)),
            Err(ProveError::InvalidRow | ProveError::Sumcheck) => (),
            Err(e) => panic!("unrelated prover failure {e:?}"),
        }
        Ok(())
    }

    pub(crate) fn evaluate_rows(w: &Witness) -> Rows {
        w.streams
            .iter()
            .enumerate()
            .map(|(t, stream)| {
                let spec = &w.srel.tables[t];
                let n = stream.total_rows() as usize;
                let mut p = vec![!0; n * spec.public_ties.div_ceil(32) as usize];
                let mut h = vec![!0; n.div_ceil(32) * spec.num_hints as usize];
                stream.fill_batch(0, n, &mut p, &mut h);
                (0..n)
                    .into_par_iter()
                    .with_min_len(8)
                    .map_init(
                        || spec.row_evaluator().unwrap(),
                        |eval, i| {
                            eval.evaluate_packed(&p, &h, n, i)
                                .unwrap_or_else(|| panic!("{} row {i}", spec.name))
                                .to_vec()
                        },
                    )
                    .collect()
            })
            .collect()
    }

    fn check_chain(w: &Witness, prove: bool) {
        use spliff_core::TerminalProfile::CompactZk;
        use spliff_prover::{folded::prove_folded_standalone, ProveError};
        use spliff_verify::VerifierKey;
        let slh = w.srel.name == "slh-dsa-64";
        let sha = w.srel.name != "leanxmss-blake3";
        let s = SrelBundle::decode(&w.srel.encode()).unwrap();
        assert!(w.srel == s);
        let counts = w
            .streams
            .iter()
            .map(|stream| stream.total_rows() as usize)
            .collect();
        let layout = spliff_verify::links::fold::Layout::new(&s, counts, &w.statement).unwrap();
        assert!(
            spliff_verify::folded::FoldedLayout::new(&s, &layout)
                .unwrap()
                .non_linear
        );
        let vk = VerifierKey::from_srel(s);
        let mut rows = evaluate_rows(w);
        assert!(linked(&vk.srel, &rows));
        if prove {
            let proof =
                prove_folded_standalone(&vk, &w.statement, &w.streams(), CompactZk).unwrap();
            assert!(vk.verify(&w.statement, &proof));
            let mut wrong = w.statement.clone();
            wrong[32] ^= 1;
            assert!(!vk.verify(&wrong, &proof));
            let mut changed = spliff_core::SpliffProof::from_bytes(&proof).unwrap();
            assert!(changed.tables.iter().any(|table| table.num_panels > 1));
            changed.sumcheck_rounds[0].0 .0[0] ^= 1;
            assert!(!vk.verify(&w.statement, &changed.to_bytes()));
        }
        let digest = &mut rows[PUBLIC as usize][0];
        let first = digit_base(slh, 0) as usize;
        digest[first] ^= true;
        assert!(!vk.srel.tables[PUBLIC as usize].check_assignment(digest));
        digest[first] ^= true;

        // The selected child and WOTS result are both bound locally.
        assert!(vk
            .srel
            .hotwire
            .as_ref()
            .unwrap()
            .bindings
            .iter()
            .all(|link| !matches!(link, WireLink::Product { .. })));
        let mut check_output = |id: u16, base: u32, max_width: u32| {
            let spec = &vk.srel.tables[id as usize];
            let row = &mut rows[id as usize][0];
            eprintln!("{}: {} wires", spec.name, spec.num_wires);
            assert!(spec.num_wires <= max_width);
            row[base as usize] ^= true;
            assert!(!spec.check_assignment(row));
            row[base as usize] ^= true;
        };
        // Widths of the original hash tables without any product limbs.
        let path = PathLayout::new(slh, sha);
        if slh {
            check_output(PATH, path.child, 59786);
            check_output(WOTS, WOTS_OUT, 59394);
        } else {
            check_output(PATH, path.child, if sha { 39990 } else { 30165 });
        }
        let active = if slh {
            rows[WOTS as usize]
                .iter()
                .position(|r| r[WOTS_ACTIVE as usize])
                .unwrap()
        } else {
            rows[BEGIN as usize]
                .iter()
                .position(|r| !r[STAGE as usize])
                .unwrap()
        };
        let parent = rows[PATH as usize].len() - 2;
        let side = usize::from(!rows[PATH as usize][parent][path.pos as usize + path.levels - 1]);

        let mut reject = |changes: &[Replace<'_>]| {
            let mut streams = w.streams();
            let mut statement = w.statement.clone();
            let mut saved = vec![];
            for change in changes {
                let (t, r) = (change.table, change.row);
                streams[t] = change;
                let spec = &vk.srel.tables[t];
                let p: Vec<_> = (0..spec.public_ties as usize)
                    .map(|i| change.public[i / 32] >> (i % 32) & 1 != 0)
                    .collect();
                let h: Vec<_> = change.hints.iter().map(|&x| x != 0).collect();
                let row = spec
                    .checked_row(&p, &h)
                    .expect("mutation must satisfy the local matrix");
                for (dst, word) in statement.chunks_exact_mut(4).zip(&change.public) {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
                saved.push((t, r, std::mem::replace(&mut rows[t][r], row)));
            }
            assert!(!linked(&vk.srel, &rows));
            if prove {
                match prove_folded_standalone(&vk, &statement, &streams, CompactZk) {
                    Err(ProveError::InvalidRow | ProveError::Sumcheck) => (),
                    Ok(bytes) => assert!(!vk.verify(&statement, &bytes)),
                    Err(e) => panic!("unrelated prover failure: {e:?}"),
                }
            }
            for (t, r, row) in saved {
                rows[t][r] = row;
            }
        };

        // Change the last sibling in a packed row. Its preceding hashes
        // still check, but the next row must reject the changed digest.
        let mut gate = Replace::new(w, PATH, parent);
        gate.hints[256 * (path.levels - 1) + 128 * side] ^= 1;
        reject(&[gate]);

        // Changing a selected interior child breaks the local matrix.
        let mut interior = Replace::new(w, PATH, parent);
        interior.hints[256 * (path.levels - 1) + 128 * (1 - side)] ^= 1;
        let h: Vec<_> = interior.hints.iter().map(|&x| x != 0).collect();
        assert!(!vk.srel.tables[PATH as usize].check_forward_satisfies_matrix(&[], &h));

        // Break the CV supplied to the second message block.
        let continuation = if sha { 2 } else { 1 };
        let mut cv = Replace::new(w, HASH, continuation);
        cv.hints[0] ^= 1;
        reject(&[cv]);

        // Substitute a different well-formed codeword or checksum.
        let mut digits = Replace::new(w, PUBLIC, 0);
        let size = (digit_base(slh, 1) - digit_base(slh, 0)) as usize;
        digits.hints.copy_within(size..2 * size, 0);
        reject(&[digits]);
        if slh {
            let mut step = Replace::new(w, WOTS, active);
            step.hints[(WOTS_ACTIVE - 2) as usize] = 0;
            reject(&[step]);
            let mut boundary = Replace::new(w, WOTS, 1);
            boundary.hints[0] ^= 1;
            reject(&[boundary]);
        } else {
            let mut start = Replace::new(w, BEGIN, active);
            start.hints[(STAGE - 2) as usize] = 1;
            reject(&[start]);
            // A broken live state must fail even with all fixed links intact.
            let mut start = Replace::new(w, BEGIN, 0);
            start.hints[(VALUE - 2) as usize] ^= 1;
            reject(&[start]);
        }
        // Alter both dense public wires and the statement. This reaches
        // the link check even when the stream matches the claimed message.
        for byte in [0, 16, 32, if slh { 63 } else { 67 }] {
            let mut claim = Replace::new(w, PUBLIC, 0);
            claim.public[byte / 4] ^= 1 << (8 * (byte % 4));
            reject(&[claim]);
        }
    }

    #[test]
    fn direct_mux_bindings() {
        use spliff_core::{PrivacyMode, SpliffProof};
        use spliff_prover::try_prove_relation;
        use spliff_verify::VerifierKey;

        // A whole compression is wider than the direct opening. Exercise
        // the identical selector and both fixed link kinds on two nodes.
        let mut w = Witness::new("direct_tree_mux", &[]);
        let mux = selector_table("tree_mux");
        w.table(mux, 2, |i, r| {
            r.bytes(&[0x55; 16]);
            r.bytes(&[0xaa; 16]);
            r.put(i as u64, 1);
        });
        let mut root = public_table("tree_root", 256, 0);
        for i in 0..128 {
            linear(&mut root, [(2 + i, 1), (130 + i, 1), (1, -1)]);
        }
        w.output_table(
            root,
            1,
            Some([[0x55; 16], [0xaa; 16]].concat()),
            1,
            |_, _| {},
        );
        let bindings = vec![
            WireLink::Pin(Port(0, 0, 258), 1, 0),
            WireLink::Pin(Port(0, 1, 258), 1, 1),
            WireLink::Copy(Port(0, 0, 259), Port(1, 0, 2), 128),
            WireLink::Copy(Port(0, 1, 259), Port(1, 0, 130), 128),
        ];
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![(1, vec![], vec![], vec![])],
            bindings,
            virtual_reads: vec![],
        });
        let vk = VerifierKey::from_srel(w.srel.clone());
        let cpu = spliff_cpu::CpuEngine::new();
        let prove = |s: &[&dyn TableInputStream]| {
            try_prove_relation(&cpu, &w.srel, &w.statement, s, PrivacyMode::default())
        };
        let proof = prove(&w.streams()).unwrap();
        assert_eq!(SpliffProof::from_bytes(&proof).unwrap().columns, 1);
        assert!(vk.verify(&w.statement, &proof));
        for bit in [0, 256] {
            let mut change = Replace::new(&w, 0, 0);
            change.hints[bit] ^= 1;
            if bit == 256 {
                change.hints.copy_within(..128, 128); // Keep the output correct, violate only Pin.
            }
            let mut streams = w.streams();
            streams[0] = &change;
            match prove(&streams) {
                Err(spliff_prover::ProveError::Sumcheck) => (),
                Ok(bytes) => assert!(!vk.verify(&w.statement, &bytes)),
                Err(e) => panic!("unexpected rejection: {e:?}"),
            }
        }
    }

    #[test]
    #[ignore = "requires BATCH_DIR with native signature batches"]
    fn native_chains() -> Result<()> {
        let dir = std::env::var_os("BATCH_DIR").ok_or("missing BATCH_DIR")?;
        for profile in ["leanxmss-blake3", "leanxmss-sha256", "slh-dsa-64"] {
            let w = batch(profile, Some(Path::new(&dir)), Some(2))?;
            check_chain(&w, false);
        }
        Ok(())
    }

    #[test]
    #[ignore = "full multi-panel signature proofs"]
    fn folded_chains() -> Result<()> {
        for profile in ["leanxmss-blake3", "leanxmss-sha256", "slh-dsa-64"] {
            let w = tree_batch(profile, &fixture(profile), Some(1))?;
            check_chain(&w, true);
        }
        Ok(())
    }

    // Check every packed digest against an independent word-level
    // compression. Consume each CPU panel before requesting the next.
    fn check_compressions(w: &Witness, blake: bool) {
        use spliff_prover::FusedTableEngine;
        let t = &w.srel.tables[0];
        let stream = w.streams[0].as_ref();
        let width = t.num_wires as usize;
        let mut seen = 0;
        spliff_cpu::CpuEngine::new()
            .trace_table(
                t,
                stream,
                spliff_core::PrivacyMode::default(),
                &mut |n, pack, data| {
                    let stride = (width * pack).next_multiple_of(256);
                    for lane in 0..n {
                        let start = lane / pack * stride + lane % pack * width + 2;
                        let read = |j: usize| {
                            let pos = start / 32 + j;
                            let window = u64::from(data[pos]) | (u64::from(data[pos + 1]) << 32);
                            (window >> (start % 32)) as u32
                        };
                        let block = Block {
                            cv: std::array::from_fn(|j| read(8 + j)),
                            words: std::array::from_fn(|j| read(16 + j)),
                            len: if blake { read(32) } else { 64 },
                            flags: if blake { read(33) } else { 0 },
                            counter: 0,
                        };
                        let expected = if blake { block.blake() } else { block.sha() };
                        assert_eq!(std::array::from_fn(read), expected, "row {}", seen + lane);
                    }
                    seen += n;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(seen as u64, stream.total_rows());
    }

    #[test]
    #[ignore = "requires BATCH_DIR with the three native signature batches"]
    fn tree_batches() -> Result<()> {
        let dir = std::env::var_os("BATCH_DIR").ok_or("missing BATCH_DIR")?;
        for (profile, count, per, width) in [
            ("slh-dsa-64", 64, 93, hashes::SHA_BITS),
            ("leanxmss-sha256", 1408, 34, hashes::SHA_BITS),
            ("leanxmss-blake3", 1408, 33, hashes::BLAKE_BITS),
        ] {
            let w = batch(profile, Some(Path::new(&dir)), None)?;
            crate::tests::check_stage1(&w, 0);
            let streams = w.streams();
            assert_eq!(streams.len(), if profile == "slh-dsa-64" { 4 } else { 6 });
            assert_eq!(streams[0].total_rows(), count * per);
            assert_eq!(streams[1].total_rows(), count);
            let counts: Vec<_> = streams.iter().map(|s| s.total_rows() as usize).collect();
            let layout =
                spliff_verify::links::fold::Layout::new(&w.srel, counts, &w.statement).unwrap();
            let folded = spliff_verify::folded::FoldedLayout::new(&w.srel, &layout).unwrap();
            assert!(folded.non_linear && folded.p_cnt[0] > 1);
            for (id, stream) in streams.iter().enumerate().skip(2) {
                crate::tests::check_stage1(&w, id);
                crate::tests::check_row(&w, id, stream.total_rows() - 1);
            }
            let t = &w.srel.tables[0];
            assert_eq!(t.num_wires, width);
            check_compressions(&w, profile == "leanxmss-blake3");
            let (pack, _) = spliff_core::b4::layout(width as usize).unwrap();
            let n = 1024 * pack;
            let stride = n / 32;
            let mut planes = vec![!0; stride * t.num_hints as usize];
            let mut single = vec![0; t.num_hints as usize];
            for start in [per - 1, count * per - n as u64] {
                streams[0].fill_batch(start, n, &mut [], &mut planes);
                for lane in [0, 1, 31, 32, n - 1] {
                    streams[0].fill_batch(start + lane as u64, 1, &mut [], &mut single);
                    for (p, &s) in planes.chunks_exact(stride).zip(&single) {
                        assert_eq!((p[lane / 32] >> (lane % 32)) & 1, s);
                    }
                    let bits: Vec<_> = single.iter().map(|&x| x != 0).collect();
                    assert!(
                        t.check_forward_satisfies_matrix(&[], &bits),
                        "{profile} {lane}"
                    );
                }
            }
            for i in 0..count {
                crate::tests::check_row(&w, 1, i);
            }
        }
        Ok(())
    }
}
