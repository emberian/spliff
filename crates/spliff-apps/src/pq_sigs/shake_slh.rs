//! FIPS 205 sections 10 and 11.1, pure mode with an empty context.
//! R is a private signature opening. Only the signer evaluates PRF_msg.
use super::{sponge::*, *};
use fips205::{
    slh_dsa_shake_128s::KG,
    traits::{KeyGen, SerDes, Signer},
};
use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng};

pub(super) const NAME: &str = "slh-dsa-shake-128s";
pub(super) const MAX: usize = 192;
const PATHS: usize = 14 * 12 + 7 * 9;
const STEPS: usize = 7 * 35 * 15;
const ABSORBS: usize = 2 + 7 * 4;
// H_msg, FORS leaves, paths, WOTS+ steps and the eight T_l sponges.
pub(super) const ROWS: usize = 1 + 14 + PATHS + STEPS + 8 + ABSORBS;
const INPUT: u32 = OUT + 1600;
const SELECT: u16 = 2;
const ABSORB: u16 = 3;
const FLAG: u32 = 2 + 256;
const CHOSEN: u32 = FLAG + 1;

pub(super) fn generate(n: usize) -> Result<Zeroizing<Vec<u8>>> {
    if !(1..=MAX).contains(&n) {
        return Err("expected 1..=192 SLH-DSA-SHAKE-128s signatures".into());
    }
    // Public benchmark seeds. Deterministic signing uses PK.seed as opt_rand.
    let (pk, sk) = KG::keygen_with_seeds(&[0; 16], &[1; 16], &[2; 16]);
    let pk = pk.into_bytes();
    let mut data = Zeroizing::new(vec![0; n * 7920]);
    data.par_chunks_exact_mut(7920)
        .enumerate()
        .try_for_each(|(i, rec)| -> Result<()> {
            rec[..32].copy_from_slice(&pk);
            rec[32..40].copy_from_slice(&(i as u64).to_le_bytes());
            let sig = sk.try_sign_with_rng(
                &mut ChaCha20Rng::from_seed([0; 32]),
                &rec[32..64],
                &[],
                false,
            )?;
            rec[64..].copy_from_slice(&sig);
            Ok(())
        })?;
    Ok(data)
}

#[derive(Default)]
pub(super) struct Record {
    aux: Auxiliary,
    states: Zeroizing<Vec<State>>,
    blocks: Zeroizing<Vec<[u64; 34]>>,
    chains: Zeroizing<Vec<(Node, Node)>>,
}

pub(super) fn record(rec: &[u8]) -> Result<Record> {
    let mut r = Record::default();
    r.states.reserve_exact(ROWS);
    r.chains.reserve_exact(STEPS);
    let sig = &rec[64..];
    let input = [&sig[..16], &rec[..32], &[0, 0], &rec[32..64]].concat();
    let digest = shake(&mut r.states, &input).map(u64::to_le_bytes);
    let mut trace = Trace {
        rows: &mut [],
        written: 0,
        aux: &mut r.aux,
    };
    let root = slh_body(
        &mut trace,
        sig,
        digest.as_flattened(),
        |_, layer, tree, typ, k, x, y, m| {
            // Full 32-byte ADRS. The high four bytes of the tree field are zero.
            let mut buf = [0u8; 48 + 35 * 16];
            buf[..16].copy_from_slice(&rec[..16]);
            buf[19] = layer;
            buf[24..32].copy_from_slice(&tree.to_be_bytes());
            buf[35] = typ;
            buf[36..40].copy_from_slice(&k.to_be_bytes());
            buf[40..44].copy_from_slice(&x.to_be_bytes());
            buf[44..48].copy_from_slice(&y.to_be_bytes());
            let data = &mut buf[..48 + m.len()];
            data[48..].copy_from_slice(m);
            let start = r.states.len();
            let output = shake(&mut r.states, data);
            // For a continuation the previous rate is input XOR message.
            // Preserve only those operands, without storing expanded hints.
            for (i, state) in r.states[start + 1..].iter().enumerate() {
                let tail = &data[136 * (i + 1)..];
                let last;
                let block = if tail.len() >= 136 {
                    &tail[..136]
                } else {
                    last = padded(tail);
                    &last[..]
                };
                let mut words = [0; 34];
                for (j, part) in block.chunks_exact(8).enumerate() {
                    words[17 + j] = u64::from_le_bytes(part.try_into().unwrap());
                    words[j] = state[j] ^ words[17 + j];
                }
                r.blocks.push(words);
            }
            let out = node(output.map(u64::to_le_bytes).as_flattened());
            if typ == 0 {
                r.chains.push((node(m), out));
            }
            out
        },
    );
    if root != rec[16..32] {
        return Err("signature root mismatch".into());
    }
    assert_eq!(
        (r.states.len(), r.blocks.len(), r.chains.len()),
        (ROWS, ABSORBS, STEPS)
    );
    Ok(r)
}

struct Plan {
    wiring: Wiring,
    absorbs: u32,
}

impl Plan {
    fn permutation(&mut self) -> Port {
        let row = self.wiring.row;
        self.wiring.row += 1;
        Port(HASH, row, INPUT)
    }

    fn hash(&mut self, mut data: Bits) -> Bits {
        let rate = RATE as usize;
        data.extend(fixed(0x1f, 8));
        data.resize(data.len().next_multiple_of(rate), Bit::Fixed(false));
        *data.last_mut().unwrap() = Bit::Fixed(true);
        let mut output = Port(HASH, 0, OUT);
        for (i, block) in data.chunks_exact(rate).enumerate() {
            let input = self.permutation();
            if i == 0 {
                self.wiring.bind(input, block);
                self.wiring
                    .bind(Port(HASH, input.1, INPUT + RATE), &fixed(0, 512));
            } else {
                let row = self.absorbs;
                self.absorbs += 1;
                self.wiring.bind(Port(ABSORB, row, BLOCK), block);
                self.wiring.links.extend([
                    WireLink::Copy(output, Port(ABSORB, row, 2), RATE as u16),
                    WireLink::Copy(Port(ABSORB, row, XOR), input, RATE as u16),
                    WireLink::Copy(
                        Port(HASH, output.1, OUT + RATE),
                        Port(HASH, input.1, INPUT + RATE),
                        512,
                    ),
                ]);
            }
            output = Port(HASH, input.1, OUT);
        }
        wires(output, 240)
    }

    // PK.seed || layer || tree || type || key pair address
    fn prefix(layer: usize, tree: &[Bit], typ: u64, leaf: &[Bit]) -> Bits {
        let mut data = wires(Port(PUBLIC, 0, 2), 128);
        data.extend(be_bytes(&fixed(layer as u64, 3), 4));
        data.extend(be_bytes(tree, 12));
        data.extend(be_bytes(&fixed(typ, 3), 4));
        data.extend(be_bytes(leaf, 4));
        data
    }

    fn node(&mut self, prefix: &[Bit], height: usize, index: &[Bit], msg: Bits) -> Bits {
        let mut data = prefix.to_vec();
        data.extend(be_bytes(&fixed(height as u64, 4), 4));
        data.extend(be_bytes(index, 4));
        data.extend(msg);
        let mut out = self.hash(data);
        out.truncate(128);
        out
    }

    fn path(&mut self, prefix: &[Bit], mut v: Bits, pos: &[Bit], depth: usize) -> Bits {
        for level in 1..=depth {
            let row = self.wiring.path;
            self.wiring.path += 1;
            self.wiring
                .bind(Port(SELECT, row, FLAG), &pos[level - 1..level]);
            self.wiring.bind(Port(SELECT, row, CHOSEN), &v);
            let pair = wires(Port(SELECT, row, 2), 256);
            v = self.node(prefix, level, &pos[level..], pair);
        }
        v
    }

    fn wots(&mut self, layer: usize, tree: &[Bit], leaf: &[Bit], v: &[Bit]) -> Bits {
        let digits = digit_base(true, layer);
        self.wiring.bind(Port(PUBLIC, 0, digits), v);
        let prefix = Self::prefix(layer, tree, 0, leaf);
        let mut ends = Vec::with_capacity(35 * 128);
        let first = self.wiring.row;
        for chain in 0..35 {
            for step in 0..15 {
                let p = self.permutation();
                let j = 15 * chain + step;
                let row = (PATHS + layer * 525 + j) as u32;
                let select = |w| Port(SELECT, row, w);
                // Each F takes exactly 64 bytes. Share this layer's prefix
                // and the constant SHAKE padding and zero capacity.
                if j == 0 {
                    self.wiring.bind(p, &prefix);
                    let mut tail = fixed(31, 1600 - 512);
                    tail[1087 - 512] = Bit::Fixed(true);
                    self.wiring.bind(Port(HASH, p.1, INPUT + 512), &tail);
                } else {
                    self.wiring.links.extend([
                        WireLink::Copy(Port(HASH, first, INPUT), p, 320),
                        WireLink::Copy(
                            Port(HASH, first, INPUT + 512),
                            Port(HASH, p.1, INPUT + 512),
                            1088,
                        ),
                    ]);
                }
                self.wiring.links.extend([
                    WireLink::Pin(
                        Port(HASH, p.1, INPUT + 320),
                        64,
                        ((chain as u64) << 32 | step as u64).swap_bytes(),
                    ),
                    WireLink::Copy(select(2), Port(HASH, p.1, INPUT + 384), 128),
                    WireLink::Copy(Port(HASH, p.1, OUT), select(130), 128),
                    WireLink::Copy(Port(PUBLIC, 0, digits + 140 + j as u32), select(FLAG), 1),
                ]);
                if step != 0 {
                    self.wiring.links.push(WireLink::Copy(
                        Port(SELECT, row - 1, CHOSEN),
                        select(2),
                        128,
                    ));
                }
                if step == 14 {
                    ends.extend(wires(select(CHOSEN), 128));
                }
            }
        }
        self.node(&Self::prefix(layer, tree, 1, leaf), 0, &[], ends)
    }

    fn compile(&mut self) {
        let mut input = vec![Bit::Private; 128];
        input.extend(wires(Port(PUBLIC, 0, 2), 256));
        input.extend(fixed(0, 16));
        input.extend(wires(Port(PUBLIC, 0, 258), 256));
        let d = self.hash(input);
        let mut tree = be_bytes(&d[168..224], 7);
        tree.truncate(54);
        let mut leaf = be_bytes(&d[224..240], 2);
        leaf.truncate(9);
        let fors = Self::prefix(0, &tree, 3, &leaf);
        let mut roots = vec![];
        for j in 0..14 {
            let mut pos: Bits = (j * 12..j * 12 + 12).rev().map(|i| d[i ^ 7]).collect();
            pos.extend(fixed(j as u64, 4));
            let v = self.node(&fors, 0, &pos, vec![Bit::Private; 128]);
            roots.extend(self.path(&fors, v, &pos, 12));
        }
        let mut v = self.node(&Self::prefix(0, &tree, 4, &leaf), 0, &[], roots);
        for layer in 0..7 {
            v = self.wots(layer, &tree, &leaf, &v);
            v = self.path(&Self::prefix(layer, &tree, 2, &[]), v, &leaf, 9);
            if layer < 6 {
                leaf = tree.drain(..9).collect();
            }
        }
        self.wiring.bind(Port(PUBLIC, 0, 130), &v);
        assert_eq!(
            (self.wiring.row, self.wiring.path, self.absorbs),
            (ROWS as u32, PATHS as u32, ABSORBS as u32)
        );
    }
}

pub(super) fn assemble(public: Vec<u8>, records: Vec<Record>) -> Witness {
    let n = public.len() / 64;
    let mut w = Witness::new(NAME, &[]);
    let records = Arc::new(records);
    let states = Arc::clone(&records);
    w.packed(hashes::keccak(false), n * ROWS, move |out| {
        out.generated(|i| states[i / ROWS].states[i % ROWS]);
    });
    record_rows(
        &mut w,
        statement_table(true),
        n,
        Some(public),
        &records,
        |records, i, r| {
            write_digits(r, &records[i].aux, true);
        },
    );
    let mut plan = Plan {
        wiring: Wiring {
            sha: false,
            row: 0,
            path: 0,
            links: vec![],
            previous: vec![],
        },
        absorbs: 0,
    };
    plan.compile();
    let mut hw = HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: plan.wiring.links,
    };
    hw.coalesce_bindings();
    let mux = selector_table("slh_shake_select");
    let per = PATHS + STEPS;
    record_rows(
        &mut w,
        mux,
        n * per,
        None,
        &records,
        move |records, i, out| {
            let record = &records[i / per];
            let j = i % per;
            if j < PATHS {
                let (pair, pos) = &record.aux.pairs[j];
                out.bytes(pair);
                out.put(u64::from(pos & 1), 1);
            } else {
                let j = j - PATHS;
                let (a, b) = &record.chains[j];
                out.bytes(a);
                out.bytes(b);
                out.put(u64::from(record.aux.wots[j / 3].1 >> (j % 3) & 1), 1);
            }
        },
    );
    let fixed = hw.bindings.len();
    let id = absorb(&mut hw.bindings, |t| {
        w.packed(t, n * ABSORBS, move |out| {
            out.generated(|i| records[i / ABSORBS].blocks[i % ABSORBS]);
        })
    });
    assert_eq!(id, ABSORB);
    // The XOR link already applies to every record.
    repeat_links(&mut hw.bindings[..fixed], n, &w);
    w.srel.hotwire = Some(hw);
    w
}
