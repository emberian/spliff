//! Seven wide Lean cones. Only the source input and the two sink results
//! are public. Each edge copies a private output bank into the destination
//! input hints, including both fan-outs and the two disjoint RV inputs.
//! Non-routed upstream operands on nodes 1..=4 are pinned as deterministic constants.
use super::*;
use contracts::public_table;
use rayon::prelude::*;
use spliff_core::srel::{Port as LinkPort, WireLink};

const NODES: [(&str, &[u8]); 7] = [
    (
        "sbpf_alu64",
        include_bytes!("../../fixtures/dag/sbpf_alu64.bin"),
    ),
    (
        "sbpf_shift64",
        include_bytes!("../../fixtures/dag/sbpf_shift64.bin"),
    ),
    (
        "fee_rollback",
        include_bytes!("../../fixtures/dag/fee_rollback.bin"),
    ),
    (
        "votor_quorum",
        include_bytes!("../../fixtures/dag/votor_quorum.bin"),
    ),
    (
        "bls384_canon",
        include_bytes!("../../fixtures/dag/bls384_canon.bin"),
    ),
    (
        "simon128",
        include_bytes!("../../fixtures/dag/simon128.bin"),
    ),
    ("rv64im", include_bytes!("../../fixtures/dag/rv64im.bin")),
];
const EDGES: [(usize, usize, usize, usize); 7] = [
    (0, 1, 0, 64),
    (1, 2, 0, 64),
    (2, 3, 0, 4),
    (3, 4, 0, 129),
    (3, 5, 0, 128),
    (5, 6, 0, 128),
    (1, 6, 128, 64),
];

struct Node {
    spec: TableSpec,
    inputs: usize,
    routed: usize,
    primary: usize,
    sink: bool,
    input_base: u32,
    output_base: u32,
    outputs: Vec<u32>,
    gates: std::ops::Range<usize>,
}

// All these descriptors use only linear gates and carry-2 gates. A
// Boolean parity and carry are determined by a single integer equation.
fn lower(id: usize) -> Result<Node> {
    let (name, bytes) = NODES[id];
    let routed: usize = EDGES
        .iter()
        .filter(|&&(_, dst, ..)| dst == id)
        .map(|&(_, _, _, width)| width)
        .sum();
    let mut src = bytes
        .splitn(2, |&b| b == b'\n')
        .nth(1)
        .ok_or("CONE1 header")?;
    fn word(s: &mut &[u8]) -> u32 {
        let (front, tail) = s.split_at(4);
        *s = tail;
        u32::from_le_bytes(front.try_into().unwrap())
    }
    let [n, inputs, outs, ties, ops] = std::array::from_fn(|_| word(&mut src) as usize);
    let first = 2 + inputs;
    let base = first + n;
    src = &src[n * 4..];
    let destinations: Vec<_> = (0..outs).map(|_| word(&mut src) as usize).collect();
    let primary = if routed == 0 { inputs } else { 0 };
    let sink = !EDGES.iter().any(|&(src, ..)| src == id);
    let terminal = if sink { outs } else { 0 };
    let mut spec = public_table(name, (primary + terminal) as u32, (inputs - primary) as u32);
    let input_base = 2 + terminal as u32;
    let mut wires = vec![0; base + ops];
    wires[1] = 1;
    for i in 0..inputs {
        wires[2 + i] = input_base + i as u32;
        if i < ties {
            wires[first + i] = wires[2 + i];
        }
    }
    let mut slot = first + ties;
    for idx in base..base + ops {
        let count = src[0];
        src = &src[1..];
        let mut terms = vec![];
        let mut carry = false;
        for _ in 0..count {
            let id = word(&mut src) as usize;
            let k = src[0] as i8;
            src = &src[1..];
            if id == slot && slot < base && k == -2 {
                carry = true;
                continue;
            }
            if id >= idx || id >= slot && id < base {
                return Err("invalid DAG cone reference".into());
            }
            terms.push((wires[id], k));
        }
        let dst = spec.num_wires;
        wires[idx] = dst;
        if carry {
            let mut add = [0; 3];
            let mut j = 0;
            for &(wire, k) in &terms {
                if k < 0 || j + k as usize > 3 {
                    return Err("bad carry arity".into());
                }
                for _ in 0..k {
                    add[j] = wire;
                    j += 1;
                }
            }
            let [x, y, z] = add;
            spec.forward_schedule.push(BitSliceOp::SkipAdd {
                dst_lo: dst,
                dst_hi: dst + 1,
                inputs: [x, x, y, y, z, z, 0],
            });
            wires[slot] = dst + 1;
            slot += 1;
            terms.push((dst + 1, -2));
            spec.num_wires += 2;
        } else {
            let mut parity = terms.iter().filter_map(|&(x, k)| (k & 1 != 0).then_some(x));
            let a = parity.next().unwrap_or(0);
            let b = parity.next().unwrap_or(0);
            if parity.next().is_some() {
                return Err("bad affine arity".into());
            }
            spec.forward_schedule.push(BitSliceOp::Xor { dst, a, b });
            spec.num_wires += 1;
        }
        terms.push((dst, -1));
        linear(&mut spec, terms);
    }
    if !src.is_empty() || slot != base {
        return Err("DAG descriptor length".into());
    }
    let outputs: Vec<_> = destinations.into_iter().map(|i| wires[i]).collect();
    let gates = spec.num_hints as usize..spec.forward_schedule.len();
    // Descriptor destinations need not be contiguous or even in wire order.
    let output_base = if sink { 2 } else { spec.num_wires };
    for (i, &o) in outputs.iter().enumerate() {
        let dst = output_base + i as u32;
        if !sink {
            spec.num_wires += 1;
            spec.forward_schedule
                .push(BitSliceOp::Xor { dst, a: o, b: 0 });
        }
        linear(&mut spec, [(o, 1), (dst, -1)]);
    }
    if name == "fee_rollback" {
        for j in 0..63u32 {
            linear(&mut spec, [(input_base + 1 + j, 1), (input_base + 64 + j, -1)]);
            linear(&mut spec, [(input_base + 1 + j, 1), (input_base + 128 + j, -1)]);
        }
    }
    if matches!(name, "fee_rollback" | "votor_quorum" | "bls384_canon") {
        linear(&mut spec, [(*outputs.last().unwrap(), 1), (1, -1)]);
    }
    Ok(Node {
        spec,
        inputs,
        routed,
        primary,
        sink,
        input_base,
        output_base,
        outputs,
        gates,
    })
}

impl Node {
    // Compute private edges for 64 independent executions at a time.
    fn evaluate(&self, input: &[u64], public_rows: &mut [u8], bits: &mut [u64], output: &mut [u64]) {
        // All descriptor operands are inputs or prior gate destinations.
        // Load the contiguous input bank once and gather the descriptor
        // outputs directly, bypassing the physical Hotwire copy gates.
        let base = self.input_base as usize;
        bits[base..base + input.len()].copy_from_slice(input);
        for op in &self.spec.forward_schedule[self.gates.clone()] {
            match *op {
                BitSliceOp::Xor { dst, a, b } => {
                    bits[dst as usize] = bits[a as usize] ^ bits[b as usize]
                }
                BitSliceOp::SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs: [a, _, b, _, c, _, _],
                } => {
                    let [x, y, z] = [a, b, c].map(|k| bits[k as usize]);
                    bits[dst_lo as usize] = x ^ y ^ z;
                    bits[dst_hi as usize] = (x & y) | ((x ^ y) & z);
                }
                _ => unreachable!(),
            }
        }
        for (dst, &wire) in output.iter_mut().zip(&self.outputs) {
            *dst = bits[wire as usize];
        }
        if public_rows.is_empty() {
            return;
        }
        let stride = self.spec.public_ties.div_ceil(32) as usize * 4;
        let lanes = public_rows.len() / stride;
        let public = if self.sink {
            &output[..]
        } else {
            &input[..self.primary]
        };
        for (word, planes) in public.chunks(32).enumerate() {
            for first in (0..lanes).step_by(32) {
                let mut tile = [0; 32];
                for (dst, &plane) in tile.iter_mut().zip(planes) {
                    *dst = (plane >> first) as u32;
                }
                crate::planes::transpose(&mut tile);
                for (i, value) in tile.into_iter().take(lanes - first).enumerate() {
                    let at = (first + i) * stride + 4 * word;
                    public_rows[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
}

fn push_pin_rows(bindings: &mut Vec<WireLink>, port: LinkPort, bits: &[bool], n: usize) {
    for (chunk_idx, chunk) in bits.chunks(64).enumerate() {
        let len = chunk.len() as u8;
        let val = chunk
            .iter()
            .enumerate()
            .fold(0u64, |acc, (j, &b)| acc | (u64::from(b) << j));
        let wire = port.2 + 64 * chunk_idx as u32;
        for (start, count) in crate::stride_runs(n) {
            let p = LinkPort(port.0, port.1 + start, wire);
            bindings.push(if count == 1 {
                WireLink::Pin(p, len, val)
            } else {
                WireLink::PinStride(p, len, val, count, 1)
            });
        }
    }
}

pub(super) fn build(w: &mut Witness, n: usize) -> Result<()> {
    let mut nodes = (0..NODES.len()).into_par_iter().map(lower).collect::<Result<Vec<_>>>()?;
    let seed =
        blake3::Hasher::new_derive_key("spliff/heterogeneous-dag/wide/v1").finalize_xof();
    let mut const_xof =
        blake3::Hasher::new_derive_key("spliff/heterogeneous-dag/constants/v1").finalize_xof();
    let mut draw_bits = |len: usize| -> Vec<bool> {
        let mut bytes = vec![0u8; len.div_ceil(8)];
        const_xof.fill(&mut bytes);
        (0..len)
            .map(|i| (bytes[i / 8] >> (i % 8)) & 1 != 0)
            .collect()
    };
    let const1 = [true, false, false, false, false, false, true, false, false];
    assert_eq!(nodes[1].inputs - nodes[1].routed, const1.len());
    let const2_tail = [false, draw_bits(1)[0], true, true, false];
    assert_eq!(nodes[2].inputs, 196);
    let mut const3 = draw_bits(nodes[3].inputs - nodes[3].routed);
    const3[63 - nodes[3].routed] = false;
    const3[127 - nodes[3].routed] = false;
    let mut const4 = draw_bits(nodes[4].inputs - nodes[4].routed);
    const4[380 - nodes[4].routed..].fill(false);

    // Prepare the fixed operands once. Each group gets disjoint slices of
    // the final buffers, including a possibly short public tail.
    let pins: [(usize, usize, &[bool]); 5] = [
        (1, 64, &const1),
        (2, 127, &[false]),
        (2, 191, &const2_tail),
        (3, 4, &const3),
        (4, 129, &const4),
    ];
    let mut defaults: Vec<_> = nodes.iter().map(|node| vec![0; node.inputs]).collect();
    for (id, start, values) in pins {
        for (dst, &bit) in defaults[id][start..].iter_mut().zip(values) {
            *dst = if bit { !0 } else { 0 };
        }
    }
    let mut traces: Vec<_> = nodes.iter().map(|node| {
        let public = n * node.spec.public_ties.div_ceil(32) as usize * 4;
        let private = n.div_ceil(64) * (node.inputs - node.primary);
        (vec![0u8; public], Zeroizing::new(vec![0u64; private]))
    }).collect();
    let mut groups: Vec<_> = (0..n.div_ceil(64)).map(|_| Vec::with_capacity(nodes.len())).collect();
    for (node, (public, private)) in nodes.iter().zip(&mut traces) {
        let stride = node.spec.public_ties.div_ceil(32) as usize * 4;
        let mut public = public.as_mut_slice();
        let mut private = private.as_mut_slice();
        for group in &mut groups {
            let (rows, tail) = public.split_at_mut(public.len().min(64 * stride));
            public = tail;
            let (hints, tail) = private.split_at_mut(node.inputs - node.primary);
            private = tail;
            group.push((rows, hints));
        }
    }
    let scratch = || {
        let mut bits = vec![0; nodes.iter().map(|node| node.spec.num_wires as usize).max().unwrap()];
        bits[1] = !0;
        let outputs: Vec<_> = nodes.iter().map(|node| vec![0; node.outputs.len()]).collect();
        (bits, outputs)
    };
    groups.into_par_iter().enumerate().with_min_len(4).for_each_init(
        scratch,
        |(bits, outputs), (group, buffers)| {
            let mut bytes = [[0; 8]; 128];
            let mut stream = seed.clone();
            stream.set_position((group * bytes.as_flattened().len()) as u64);
            stream.fill(bytes.as_flattened_mut());
            let mut source = [0; 136];
            for (dst, b) in source.iter_mut().zip(bytes) {
                *dst = u64::from_le_bytes(b);
            }
            for (k, (public, private)) in buffers.into_iter().enumerate() {
                let input: &[u64] = if k == 0 {
                    &source
                } else {
                    private.copy_from_slice(&defaults[k]);
                    for (src, dst, offset, width) in EDGES {
                        if k == dst {
                            private[offset..offset + width].copy_from_slice(&outputs[src][..width]);
                        }
                    }
                    if k == 2 {
                        private.copy_within(1..64, 64);
                        private.copy_within(1..64, 128);
                    }
                    private
                };
                nodes[k].evaluate(input, public, bits, &mut outputs[k]);
            }
        },
    );
    // Hotwire requires a cycle region. Index the source by the batch row,
    // with no transition state between independent DAG executions.
    let mut bindings = Vec::new();
    for (src, dst, offset, width) in EDGES {
        let from = LinkPort(src as u16, 0, nodes[src].output_base);
        let to = LinkPort(dst as u16, 0, nodes[dst].input_base + offset as u32);
        crate::copy_rows(&mut bindings, from, to, width as u16, n, 1);
    }
    for (id, offset, values) in pins {
        let port = LinkPort(id as u16, 0, nodes[id].input_base + offset as u32);
        push_pin_rows(&mut bindings, port, values, n);
    }
    let bits = n.next_power_of_two().ilog2().max(1) as u8;
    let source = &mut nodes[0].spec;
    let first = source.num_wires;
    for _ in 0..2 * bits {
        source.forward_schedule.push(BitSliceOp::Hint {
            dst: source.num_wires,
            hint_idx: source.num_hints,
        });
        source.num_wires += 1;
        source.num_hints += 1;
    }
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![(0, pointer(source, first, bits), vec![], vec![])],
        virtual_reads: vec![],
        bindings,
    });
    for (id, (node, (public, private))) in nodes.into_iter().zip(traces).enumerate() {
        let width = node.inputs - node.primary;
        let data = (node.spec.public_ties != 0).then_some(public);
        let source = Packed::new(n, &node.spec, move |out| {
            if id == 0 {
                out.pointer(bits, |i| i as u64);
            } else {
                out.copy_groups(width, &private);
            }
        });
        w.with_outputs(node.spec, source, data, 1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_prover::try_prove_relation;
    use spliff_verify::VerifierKey;

    #[test]
    fn private_fanout_and_join_span_batches() -> Result<()> {
        let small = contract("heterogeneous-dag", 3)?;
        let w = contract("heterogeneous-dag", 513)?;
        assert_eq!(w.public_bits, 513 * (136 + 1 + 64));
        assert_eq!(&w.statement[..3 * 17], &small.statement[..3 * 17]);
        let hw = w.srel.hotwire.as_ref().unwrap();
        assert_eq!(hw.bindings.len(), small.srel.hotwire.as_ref().unwrap().bindings.len());
        assert_eq!(hw.bindings.len(), EDGES.len() + 11);
        for i in [0, 1, 63, 64, 511, 512] {
            let rows: Vec<_> = (0..7)
                .map(|id| crate::tests::check_row(&w, id, i))
                .collect();
            for &link in &hw.bindings {
                match link.instance(i as u16).unwrap() {
                    WireLink::Copy(a, b, len) => {
                        let bits = |LinkPort(t, r, base)| {
                            assert_eq!(r, i as u32);
                            assert!(base >= 2 + w.srel.tables[t as usize].public_ties);
                            &rows[t as usize][base as usize..][..len as usize]
                        };
                        assert_eq!(bits(a), bits(b));
                    }
                    WireLink::Pin(LinkPort(t, r, base), len, expected) => {
                        assert_eq!(r, i as u32);
                        assert!(base >= 2 + w.srel.tables[t as usize].public_ties);
                        let got: u64 = (0..len)
                            .map(|j| u64::from(rows[t as usize][base as usize + j as usize]) << j)
                            .sum();
                        assert_eq!(got, expected);
                    }
                    other => panic!("unexpected binding {other:?}"),
                }
            }
        }
        Ok(())
    }

    // The receiver's row is valid on its own, but its input differs from
    // the sender's output in the first bit of the edge 3 -> 4, or in a
    // pinned constant operand on node 4.
    #[test]
    fn independently_valid_receiver_with_wrong_input_is_rejected() -> Result<()> {
        struct Change<'a>(&'a dyn TableInputStream, usize);
        impl TableInputStream for Change<'_> {
            fn total_rows(&self) -> u64 {
                self.0.total_rows()
            }
            fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
                self.0.fill_batch(start, n, p, h);
                if start == 0 && n != 0 {
                    h[self.1] ^= 1;
                }
            }
        }
        let w = contract("heterogeneous-dag", 3)?;
        let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
        let cpu = spliff_cpu::CpuEngine::new();
        let prove = |streams: &[&dyn TableInputStream]| {
            try_prove_relation(
                &cpu,
                &w.srel,
                &w.statement,
                streams,
                PrivacyMode::default(),
            )
        };
        let streams = w.streams();
        let proof = prove(&streams).unwrap();
        assert!(vk.verify(&w.statement, &proof));
        // Both flipping routed bit 0 (edge 3 -> 4) and flipping pinned
        // constant bit 129 keep the BLS encoding canonical locally; the
        // strided CopyStride / PinStride bindings must reject both.
        for bit_idx in [0usize, 129usize] {
            let changed = Change(streams[4], bit_idx);
            let mut hints = vec![0; w.srel.tables[4].num_hints as usize];
            let mut public = [0];
            changed.fill_batch(0, 1, &mut public, &mut hints);
            let bits: Vec<_> = hints.iter().map(|&v| v == 1).collect();
            assert!(w.srel.tables[4].check_forward_satisfies_matrix(&[true], &bits));
            let mut forged = streams.clone();
            forged[4] = &changed;
            match prove(&forged) {
                Ok(bad) => assert!(!vk.verify(&w.statement, &bad)),
                Err(
                    spliff_prover::ProveError::InvalidRow | spliff_prover::ProveError::Sumcheck,
                ) => {}
                Err(e) => panic!("unrelated prover failure: {e:?}"),
            }
        }
        Ok(())
    }
}
