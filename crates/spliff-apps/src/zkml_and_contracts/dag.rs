//! Seven wide Lean cones. Only the source input and the two sink results
//! are public. Each edge copies a private output bank into the destination
//! input hints, including both fan-outs and the two disjoint RV inputs.
use super::*;
use contracts::public_table;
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
    public: Vec<u8>,
    private: Vec<u64>,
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
        public: vec![],
        private: vec![],
    })
}

impl Node {
    // Compute private edges for 64 independent executions at a time.
    fn evaluate(&mut self, input: &[u64], lanes: usize) -> Vec<u64> {
        let mut bits = vec![0u64; self.spec.num_wires as usize];
        bits[1] = !0;
        bits[2..2 + self.primary].copy_from_slice(&input[..self.primary]);
        let private = &input[self.primary..];
        self.private.extend(private);
        for op in &self.spec.forward_schedule {
            match *op {
                BitSliceOp::Hint { dst, hint_idx } => {
                    bits[dst as usize] = private[hint_idx as usize]
                }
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
        let output: Vec<_> = self.outputs.iter().map(|&k| bits[k as usize]).collect();
        let stride = self.spec.public_ties.div_ceil(32) as usize * 4;
        let start = self.public.len();
        self.public.resize(start + lanes * stride, 0);
        let public = if self.sink {
            &output[..]
        } else {
            &input[..self.primary]
        };
        for (j, &plane) in public.iter().enumerate() {
            for i in 0..lanes {
                self.public[start + i * stride + j / 8] |= (((plane >> i) & 1) as u8) << (j % 8);
            }
        }
        output
    }
}

pub(super) fn build(w: &mut Witness, n: usize) -> Result<()> {
    let mut nodes = (0..NODES.len()).map(lower).collect::<Result<Vec<_>>>()?;
    let mut seed =
        blake3::Hasher::new_derive_key("spliff/heterogeneous-dag/wide/v1").finalize_xof();
    for start in (0..n).step_by(64) {
        let mut output: Vec<Vec<u64>> = vec![];
        for (k, node) in nodes.iter_mut().enumerate() {
            let mut input = vec![0u64; node.inputs];
            for x in &mut input[node.routed..] {
                let mut b = [0; 8];
                seed.fill(&mut b);
                *x = u64::from_le_bytes(b);
            }
            for (src, dst, offset, width) in EDGES {
                if k == dst {
                    input[offset..offset + width].copy_from_slice(&output[src][..width]);
                }
            }
            match k {
                0 => input[128..].fill(0),
                1 => {
                    input[64..].fill(0);
                    input[64] = !0;
                    input[70] = !0;
                }
                2 => {
                    input.copy_within(1..64, 64);
                    input[127] = 0;
                    input.copy_within(64..128, 128);
                    input[193] = !0;
                    input[194] = !0;
                    input[195] = 0;
                }
                3 => {
                    input[63] = 0;
                    input[127] = 0;
                }
                4 => input[380..].fill(0),
                _ => {}
            }
            output.push(node.evaluate(&input, (n - start).min(64)));
        }
    }
    // Hotwire requires a cycle region. Index the source by the batch row,
    // with no transition state between independent DAG executions.
    let mut bindings = Vec::with_capacity(n * EDGES.len());
    for row in 0..n as u32 {
        for (src, dst, offset, width) in EDGES {
            let from = LinkPort(src as u16, row, nodes[src].output_base);
            let to = LinkPort(dst as u16, row, nodes[dst].input_base + offset as u32);
            bindings.push(WireLink::Copy(from, to, width as u16));
        }
    }
    let bits = n.next_power_of_two().ilog2() as u8;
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
    for (id, node) in nodes.into_iter().enumerate() {
        let width = node.inputs - node.primary;
        let data = (node.spec.public_ties != 0).then_some(node.public);
        let private = node.private;
        w.output_table(node.spec, n, data, 1, move |i, r| {
            let start = i / 64 * width;
            for x in &private[start..start + width] {
                r.put((x >> (i % 64)) & 1, 1);
            }
            if id == 0 {
                r.pointer(i as u64, bits);
            }
        });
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
        let w = contract("heterogeneous-dag", 65)?;
        assert_eq!(w.public_bits, 65 * (136 + 1 + 64));
        let hw = w.srel.hotwire.as_ref().unwrap();
        assert_eq!(hw.bindings.len(), 65 * EDGES.len());
        for i in [0, 1, 63, 64] {
            let rows: Vec<_> = (0..7)
                .map(|id| crate::tests::check_row(&w, id, i))
                .collect();
            for &link in &hw.bindings[i as usize * 7..][..7] {
                let WireLink::Copy(a, b, len) = link else {
                    panic!()
                };
                let bits = |LinkPort(t, r, base)| {
                    assert_eq!(r, i as u32);
                    assert!(base >= 2 + w.srel.tables[t as usize].public_ties);
                    &rows[t as usize][base as usize..][..len as usize]
                };
                assert_eq!(bits(a), bits(b));
            }
        }
        Ok(())
    }

    // The receiver's row is valid on its own, but its input differs from
    // the sender's output in the first bit of the edge 3 -> 4.
    #[test]
    fn independently_valid_receiver_with_wrong_input_is_rejected() -> Result<()> {
        struct Change<'a>(&'a dyn TableInputStream);
        impl TableInputStream for Change<'_> {
            fn total_rows(&self) -> u64 {
                self.0.total_rows()
            }
            fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
                self.0.fill_batch(start, n, p, h);
                if start == 0 && n != 0 {
                    h[0] ^= 1;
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
                PrivacyMode::ZkConstantTime,
            )
        };
        let streams = w.streams();
        let proof = prove(&streams).unwrap();
        assert!(vk.verify(&w.statement, &proof));
        // Flipping the low input bit keeps the BLS encoding canonical.
        // Its local matrix and public result still agree.
        let changed = Change(streams[4]);
        let mut hints = vec![0; w.srel.tables[4].num_hints as usize];
        let mut public = [0];
        changed.fill_batch(0, 1, &mut public, &mut hints);
        let bits: Vec<_> = hints.iter().map(|&v| v == 1).collect();
        assert!(w.srel.tables[4].check_forward_satisfies_matrix(&[true], &bits));
        let mut forged = streams.clone();
        forged[4] = &changed;
        // The link 3 -> 4 must refuse it: either the honest prover does,
        // or its receipt does not verify.
        match prove(&forged) {
            Ok(bad) => assert!(!vk.verify(&w.statement, &bad)),
            Err(spliff_prover::ProveError::InvalidRow | spliff_prover::ProveError::Sumcheck) => {}
            Err(e) => panic!("unrelated prover failure: {e:?}"),
        }
        Ok(())
    }
}
