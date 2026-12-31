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
const LAYER: usize = 35 * 15;
const STEPS: usize = 7 * LAYER;
const ABSORBS: usize = 2 + 7 * 4;
// H_msg, FORS leaves, paths and the eight T_l sponges use general states.
// The 3,675 WOTS+ calls have a separate single-block, two-lane output row.
const GENERAL: usize = 1 + 14 + PATHS + 8 + ABSORBS;
pub(super) const ROWS: usize = GENERAL + STEPS;
const INPUT: u32 = OUT + 1600;
const F: u16 = 2;
// Compact F hints in little-endian order, before the ADRS byte reversal.
const START: u32 = 2;
const SEED: u32 = START + 128;
const TREE: u32 = SEED + 128;
const LEAF: u32 = TREE + 54;
const LEVEL: u32 = LEAF + 9;
const TAG: u32 = LEVEL + 3;
const FLAG: u32 = TAG + 10;
const DIGEST: u32 = FLAG + 1;
const CHOSEN: u32 = DIGEST + 128;

fn chain_table() -> TableSpec {
    let t = table("slh_shake_wots", DIGEST - 2);
    let mut message = [0; 512];
    for i in 0..128 {
        message[i] = SEED + i as u32;
        message[384 + i] = START + i as u32;
    }
    // The type is WOTS_HASH (zero). Encode the five variable fields
    // at the low end of their respective big-endian ADRS words.
    for (last, base, bits) in [
        (19, LEVEL, 3),
        (31, TREE, 54),
        (39, LEAF, 9),
        (43, TAG, 6),
        (47, TAG + 6, 4),
    ] {
        for i in 0..bits {
            message[8 * (last - i / 8) + i % 8] = base + i as u32;
        }
    }
    let (mut t, out) = hashes::TreeNodes::shake_node(t, &message);
    assert_eq!(out, DIGEST);
    choose(&mut t, START, DIGEST, FLAG, CHOSEN, CHOSEN + 128, true);
    t
}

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
    blocks: Zeroizing<Vec<(usize, [u64; 17])>>,
    starts: Zeroizing<Vec<Node>>,
    directions: Zeroizing<Vec<u8>>,
    seed: Node,
}

pub(super) fn record(rec: &[u8]) -> Result<Record> {
    let mut r = Record::default();
    r.states.reserve_exact(GENERAL);
    r.blocks.reserve_exact(ABSORBS);
    r.starts.reserve_exact(STEPS - WOTS_ROWS);
    r.aux.wots.reserve_exact(WOTS_ROWS);
    r.aux.pairs.reserve_exact(PATHS);
    r.seed = node(rec);
    r.directions.resize(GENERAL, 0);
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
        |trace, layer, tree, typ, k, x, y, m| {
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
            if typ == 0 {
                // Only the chain input is needed for replay. Do not retain
                // a 200-byte sponge state or a duplicate digest for F.
                // slh_body already keeps the first input of each triple.
                if y % 3 != 0 {
                    r.starts.push(node(m));
                }
                let mut state = [0; 25];
                for (lane, bytes) in state.iter_mut().zip(data.chunks_exact(8)) {
                    *lane = u64::from_le_bytes(bytes.try_into().unwrap());
                }
                state[8] = 31;
                state[16] = 1 << 63;
                keccak::f1600(&mut state);
                return node(state.map(u64::to_le_bytes).as_flattened());
            }
            let start = r.states.len();
            if typ == 2 || (typ == 3 && x != 0) {
                r.directions[start] = (trace.aux.pairs.last().unwrap().1 & 1) as u8;
            }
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
                let before = std::array::from_fn(|j| {
                    state[j] ^ u64::from_le_bytes(block[8 * j..][..8].try_into().unwrap())
                });
                r.blocks.push((start + 1 + i, before));
            }
            node(output.map(u64::to_le_bytes).as_flattened())
        },
    );
    if root != rec[16..32] {
        return Err("signature root mismatch".into());
    }
    assert_eq!(
        (r.states.len(), r.blocks.len(), r.starts.len()),
        (GENERAL, ABSORBS, STEPS - WOTS_ROWS)
    );
    Ok(r)
}

struct Plan {
    wiring: Wiring,
    absorbs: u32,
    direction: u32,
    prefix_row: u32,
    record: TableSpec,
    rates: u32,
}

impl Plan {
    fn permutation(&mut self) -> Port {
        let row = self.wiring.row;
        self.wiring.row += 1;
        Port(HASH, row, INPUT)
    }

    // Recover the message from the two consecutive rate states. Its
    // variable prefix consists of linked node bits. Fixed padding only
    // needs equality or complementation, with no carry or message wire.
    fn continuation(&mut self, output: Port, input: Port, block: &[Bit]) {
        let before = self.rates + self.absorbs * 2 * RATE;
        let after = before + RATE;
        self.absorbs += 1;
        self.wiring.links.extend([
            WireLink::Copy(output, Port(PUBLIC, 0, before), RATE as u16),
            WireLink::Copy(Port(PUBLIC, 0, after), input, RATE as u16),
            WireLink::Copy(
                Port(HASH, output.1, OUT + RATE),
                Port(HASH, input.1, INPUT + RATE),
                512,
            ),
        ]);
        let n = block
            .iter()
            .take_while(|b| matches!(b, Bit::Wire(_)))
            .count();
        let t = &mut self.record;
        let msg = t.num_wires;
        t.num_wires += 2 * n as u32;
        self.wiring.bind(Port(PUBLIC, 0, msg), &block[..n]);
        for j in 0..RATE {
            let (a, b) = (before + j, after + j);
            if j < n as u32 {
                let dst_lo = msg + j;
                let dst_hi = dst_lo + n as u32;
                t.forward_schedule.push(BitSliceOp::SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs: [a, a, b, b, 0, 0, 0],
                });
                linear(t, [(a, 1), (b, 1), (dst_lo, -1), (dst_hi, -2)]);
            } else {
                match block[j as usize] {
                    Bit::Fixed(false) => linear(t, [(a, 1), (b, -1)]),
                    Bit::Fixed(true) => linear(t, [(a, 1), (b, 1), (1, -1)]),
                    _ => unreachable!("expected SHAKE padding"),
                }
            }
        }
    }

    fn hash(&mut self, mut data: Bits) -> Bits {
        let rate = RATE as usize;
        let bytes = data.len() / 8;
        assert!(bytes <= 82 || bytes >= 136);
        data.extend(fixed(0x1f, 8));
        data.resize(data.len().next_multiple_of(rate), Bit::Fixed(false));
        *data.last_mut().unwrap() = Bit::Fixed(true);
        let mut output = Port(HASH, 0, OUT);
        for (i, block) in data.chunks_exact(rate).enumerate() {
            let input = self.permutation();
            if i == 0 {
                // Every one-block message ends by byte 82. Reuse the
                // zero suffix, final padding bit and capacity of H_msg.
                let shared = if data.len() == rate { 83 * 8 } else { rate };
                if input.1 == 0 {
                    self.wiring.bind(input, block);
                    self.wiring
                        .bind(Port(HASH, 0, INPUT + RATE), &fixed(0, 512));
                } else {
                    self.wiring.bind(input, &block[..shared]);
                    self.wiring.links.push(WireLink::Copy(
                        Port(HASH, 0, INPUT + shared as u32),
                        Port(HASH, input.1, INPUT + shared as u32),
                        (1600 - shared) as u16,
                    ));
                }
            } else {
                self.continuation(output, input, block);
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
        // Each path reuses the same PK.seed and 24-byte address prefix.
        // Compare the symbolic sources, never private node contents.
        let mut data = if self.wiring.previous == prefix {
            wires(Port(HASH, self.prefix_row, INPUT), prefix.len())
        } else {
            self.prefix_row = self.wiring.row;
            self.wiring.previous = prefix.to_vec();
            prefix.to_vec()
        };
        data.extend(be_bytes(&fixed(height as u64, 4), 4));
        data.extend(be_bytes(index, 4));
        data.extend(msg);
        let mut out = self.hash(data);
        out.truncate(128);
        out
    }

    fn path(&mut self, prefix: &[Bit], mut v: Bits, pos: &[Bit], depth: usize) -> Bits {
        for level in 1..=depth {
            let row = self.wiring.row;
            self.wiring.path += 1;
            self.wiring
                .bind(Port(HASH, row, self.direction), &pos[level - 1..level]);
            self.wiring.bind(Port(HASH, row, self.direction + 1), &v);
            // The in-row mux selects the child directly from the message.
            v = self.node(prefix, level, &pos[level..], vec![Bit::Private; 256]);
        }
        v
    }

    fn wots(&mut self, layer: usize, tree: &[Bit], leaf: &[Bit], v: &[Bit]) -> Bits {
        let digits = digit_base(true, layer);
        self.wiring.bind(Port(PUBLIC, 0, digits), v);
        let first = (layer * LAYER) as u32;
        let mut prefix = wires(Port(PUBLIC, 0, 2), 128);
        prefix.extend(tree);
        prefix.resize(128 + 54, Bit::Fixed(false));
        prefix.extend(leaf);
        prefix.extend(fixed(layer as u64, 3));
        self.wiring.bind(Port(F, first, SEED), &prefix);
        let mut ends = Vec::with_capacity(35 * 128);
        for j in 0..LAYER as u32 {
            let row = first + j;
            self.wiring.links.push(WireLink::Copy(
                Port(PUBLIC, 0, digits + 140 + j),
                Port(F, row, FLAG),
                1,
            ));
            if j % 15 == 14 {
                ends.extend(wires(Port(F, row, CHOSEN), 128));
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
            (GENERAL as u32, PATHS as u32, ABSORBS as u32)
        );
    }
}

pub(super) fn assemble(public: Vec<u8>, records: Vec<Record>) -> Witness {
    let n = public.len() / 64;
    let mut w = Witness::new(NAME, &[]);
    let records = Arc::new(records);
    let states = Arc::clone(&records);
    let mut t = hashes::keccak(false);
    let direction = t.num_wires;
    t.forward_schedule.push(BitSliceOp::Hint {
        dst: direction,
        hint_idx: t.num_hints,
    });
    t.num_hints += 1;
    t.num_wires += 257;
    choose(
        &mut t,
        INPUT + 384,
        INPUT + 512,
        direction,
        direction + 1,
        direction + 129,
        true,
    );
    w.packed(t, n * GENERAL, move |out| {
        out.generated(|i| states[i / GENERAL].states[i % GENERAL]);
        out.bits(1, |i| states[i / GENERAL].directions[i % GENERAL].into());
    });
    // Put the 30 T_l absorptions in the record row. This avoids a
    // separate padded B4 group and a per-bit cross-row XOR sumcheck.
    let mut record = statement_table(true);
    let rates = record.num_wires;
    for _ in 0..2 * RATE * ABSORBS as u32 {
        record.forward_schedule.push(BitSliceOp::Hint {
            dst: record.num_wires,
            hint_idx: record.num_hints,
        });
        record.num_hints += 1;
        record.num_wires += 1;
    }
    let mut plan = Plan {
        wiring: Wiring {
            sha: false,
            row: 0,
            path: 0,
            links: vec![],
            previous: vec![],
        },
        absorbs: 0,
        direction,
        prefix_row: 0,
        rates,
        record,
    };
    plan.compile();
    record_rows(
        &mut w,
        plan.record,
        n,
        Some(public),
        &records,
        |records, i, r| {
            write_digits(r, &records[i].aux, true);
            for (index, before) in records[i].blocks.iter() {
                for &word in before.iter().chain(&records[i].states[*index][..17]) {
                    r.put(word, 64);
                }
            }
        },
    );
    let mut hw = HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: plan.wiring.links,
    };
    hw.coalesce_bindings();
    let chains = Arc::clone(&records);
    let id = w.packed(chain_table(), n * STEPS, move |out| {
        out.generated(|i| {
            let r = &chains[i / STEPS];
            let j = i % STEPS;
            let value = if j % 3 == 0 {
                &r.aux.wots[j / 3].0
            } else {
                &r.starts[2 * (j / 3) + j % 3 - 1]
            };
            let node = |v: &Node, start| u64::from_le_bytes(v[start..][..8].try_into().unwrap());
            [
                node(value, 0),
                node(value, 8),
                node(&r.seed, 0),
                node(&r.seed, 8),
            ]
        });
        out.bits(63, |i| {
            let (tree, leaf) = chains[i / STEPS].aux.addresses[i % STEPS / LAYER];
            tree | (u64::from(leaf) << 54)
        });
        out.bits(14, |i| {
            let j = i % STEPS;
            let active = chains[i / STEPS].aux.wots[j / 3].1 >> (j % 3) & 1;
            (j / LAYER | j % LAYER / 15 << 3 | j % 15 << 9 | (active as usize) << 13) as u64
        });
    });
    assert_eq!(id, F);
    repeat_links(&mut hw.bindings, n, &w);
    // The address and step pattern repeats across all layers and records.
    for j in 0..LAYER as u32 {
        if j != 0 {
            copy_rows(
                &mut hw.bindings,
                Port(F, 0, SEED),
                Port(F, j, SEED),
                (TAG - SEED) as u16,
                n * 7,
                LAYER as u32,
            );
        }
        hw.bindings.push(WireLink::PinStride(
            Port(F, j, TAG),
            10,
            u64::from(j / 15 | (j % 15) << 6),
            (n * 7) as u16,
            LAYER as u32,
        ));
    }
    for step in 1..15 {
        copy_rows(
            &mut hw.bindings,
            Port(F, step - 1, CHOSEN),
            Port(F, step, START),
            128,
            n * 7 * 35,
            15,
        );
    }
    w.srel.hotwire = Some(hw);
    w
}

#[test]
fn chain_digest_and_selection() {
    let t = chain_table();
    assert!(t.num_wires < 98_000);
    for active in [false, true] {
        let hints: Vec<_> = (2..DIGEST)
            .map(|w| {
                if w == FLAG {
                    active
                } else {
                    (w * 17 % 41) < 21
                }
            })
            .collect();
        let mut row = t.checked_row(&[], &hints).unwrap();
        let mut bytes = [0u8; 64];
        for (last, base, width) in [
            (19, LEVEL, 3),
            (31, TREE, 54),
            (39, LEAF, 9),
            (43, TAG, 6),
            (47, TAG + 6, 4),
        ] {
            let value = row[base as usize..][..width]
                .iter()
                .rev()
                .fold(0u64, |v, &b| 2 * v + b as u64);
            bytes[last - 3..=last].copy_from_slice(&(value as u32).to_be_bytes());
            if base == TREE {
                bytes[24..32].copy_from_slice(&value.to_be_bytes());
            }
        }
        for (offset, base) in [(0, SEED), (48, START)] {
            for j in 0..128 {
                bytes[offset + j / 8] |= (row[base as usize + j] as u8) << (j % 8);
            }
        }
        let expected = shake(&mut vec![], &bytes);
        for j in 0..128 {
            let b = expected[j / 64] >> (j % 64) & 1 != 0;
            assert_eq!(row[DIGEST as usize + j], b);
            assert_eq!(
                row[CHOSEN as usize + j],
                if active { b } else { row[START as usize + j] }
            );
        }
        for wire in [DIGEST, CHOSEN, CHOSEN + 128, t.num_wires - 1] {
            row[wire as usize] ^= true;
            assert!(!t.check_assignment(&row));
            row[wire as usize] ^= true;
        }
    }
}
