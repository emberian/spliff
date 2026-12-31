//! Seven wide Lean cones. Only the source input and the two sink results
//! are public. Each edge copies a private output bank into the destination
//! input hints, including both fan-outs and the two disjoint RV inputs.
//! Fixed operands are built into the relation as references to wires 0 and 1.
use super::*;
use contracts::public_table;
use rayon::prelude::*;
use spliff_core::srel::Port as LinkPort;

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
fn lower(id: usize, fixed: &[bool]) -> Result<Node> {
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
    assert_eq!(inputs, primary + routed + fixed.len());
    let mut spec = public_table(name, (primary + terminal) as u32, routed as u32);
    let input_base = 2 + terminal as u32;
    let mut wires = vec![0; base + ops];
    wires[1] = 1;
    for i in 0..inputs {
        wires[2 + i] = match (id, i) {
            // Both copies of the 63-bit fee operand alias the source.
            (2, 64..=126) => wires[2 + i - 63],
            (2, 128..=190) => wires[2 + i - 127],
            _ if i < primary + routed => input_base + i as u32,
            _ => u32::from(fixed[i - routed]),
        };
        if i < ties {
            wires[first + i] = wires[2 + i];
        }
    }
    // Place real gate results directly in edge order. An aliased result
    // (a constant or an input) still needs a physical copy in the bank.
    let output_base = if sink { 2 } else { spec.num_wires };
    let mut target = vec![None; wires.len()];
    let mut used = vec![false; wires.len()];
    for (i, &dst) in destinations.iter().enumerate() {
        used[dst] = true;
        if !sink {
            target[dst] = Some(output_base + i as u32);
            spec.num_wires += 1;
        }
    }
    let allocate = |spec: &mut TableSpec, idx: usize| {
        target[idx].unwrap_or_else(|| {
            spec.num_wires += 1;
            spec.num_wires - 1
        })
    };
    let mut scan = src;
    for _ in 0..ops {
        let count = scan[0];
        scan = &scan[1..];
        for _ in 0..count {
            let wire = word(&mut scan) as usize;
            *used.get_mut(wire).ok_or("DAG operand index")? = true;
            scan = &scan[1..];
        }
    }
    let mut slot = first + ties;
    for idx in base..base + ops {
        let count = src[0];
        src = &src[1..];
        let mut terms = Vec::with_capacity(count as usize + 1);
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
            add.sort_unstable();
            let [x, y, z] = add;
            if x == y || y == z {
                // 2a + b has low bit b and high bit a, even if a = b.
                wires[idx] = if x == y { z } else { x };
                wires[slot] = y;
            } else {
                let high = allocate(&mut spec, slot);
                wires[slot] = high;
                let low = used[idx].then(|| allocate(&mut spec, idx));
                wires[idx] = low.unwrap_or(0);
                Builder::new(&mut spec).count3(add, low, high);
            }
            slot += 1;
        } else {
            terms.retain(|&(x, _)| x != 0);
            match terms.as_slice() {
                [] => continue,
                &[(x, 1)] => {
                    wires[idx] = x;
                    continue;
                }
                &[(x, a), (y, b)] if x == y && a == -b => continue,
                _ => {}
            }
            let mut parity = terms.iter().filter_map(|&(x, k)| (k & 1 != 0).then_some(x));
            let a = parity.next().unwrap_or(0);
            let b = parity.next().unwrap_or(0);
            if parity.next().is_some() {
                return Err("bad affine arity".into());
            }
            // Preserve the full integer row even when parity is constant:
            // affine descriptors can also assert that an input is one.
            if a != b {
                let dst = allocate(&mut spec, idx);
                wires[idx] = dst;
                spec.forward_schedule.push(BitSliceOp::Xor { dst, a, b });
                terms.push((dst, -1));
            }
            linear(&mut spec, terms);
        }
    }
    if !src.is_empty() || slot != base {
        return Err("DAG descriptor length".into());
    }
    let outputs: Vec<_> = destinations.into_iter().map(|i| wires[i]).collect();
    let gates = spec.num_hints as usize..spec.forward_schedule.len();
    for (i, &o) in outputs.iter().enumerate() {
        let dst = output_base + i as u32;
        if dst == o {
            continue;
        }
        if !sink {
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
    fn evaluate(
        &self,
        input: &[u64],
        public_rows: &mut [u8],
        bits: &mut [u64],
        output: &mut [u64],
    ) {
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
                BitSliceOp::Maj3 { dst, a, b, c } => {
                    let [x, y, z] = [a, b, c].map(|k| bits[k as usize]);
                    bits[dst as usize] = (x & y) | ((x ^ y) & z);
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
            let mut tile = [0; 32];
            tile[..planes.len()].copy_from_slice(planes);
            crate::planes::transpose_pair(&mut tile);
            for i in 0..lanes {
                let at = i * stride + 4 * word;
                let value = (tile[i % 32] >> (i & 32)) as u32;
                public_rows[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
}

pub(super) fn build(w: &mut Witness, n: usize) -> Result<()> {
    let seed = blake3::Hasher::new_derive_key("spliff/heterogeneous-dag/wide/v1").finalize_xof();
    let mut const_xof =
        blake3::Hasher::new_derive_key("spliff/heterogeneous-dag/constants/v1").finalize_xof();
    let mut draw_bits = |len: usize| -> Vec<bool> {
        let mut bytes = vec![0u8; len.div_ceil(8)];
        const_xof.fill(&mut bytes);
        (0..len)
            .map(|i| (bytes[i / 8] >> (i % 8)) & 1 != 0)
            .collect()
    };
    let mut fixed: [Vec<bool>; 7] = std::array::from_fn(|_| vec![]);
    fixed[1] = vec![true, false, false, false, false, false, true, false, false];
    fixed[2] = vec![false; 196 - 64];
    fixed[2][191 - 64..].copy_from_slice(&[false, draw_bits(1)[0], true, true, false]);
    fixed[3] = draw_bits(257 - 4);
    fixed[3][63 - 4] = false;
    fixed[3][127 - 4] = false;
    fixed[4] = draw_bits(384 - 129);
    fixed[4][380 - 129..].fill(false);
    let nodes = fixed
        .par_iter()
        .enumerate()
        .map(|(i, bits)| lower(i, bits))
        .collect::<Result<Vec<_>>>()?;
    let mut traces: Vec<_> = nodes
        .iter()
        .map(|node| {
            let public = n * node.spec.public_ties.div_ceil(32) as usize * 4;
            let private = n.div_ceil(64) * node.routed;
            (vec![0u8; public], Zeroizing::new(vec![0u64; private]))
        })
        .collect();
    // Each lane group owns disjoint spans in all seven final buffers.
    let mut groups: Vec<_> = (0..n.div_ceil(64))
        .map(|_| std::array::from_fn::<_, 7, _>(|_| (&mut [][..], &mut [][..])))
        .collect();
    for (k, (node, (public, private))) in nodes.iter().zip(&mut traces).enumerate() {
        let stride = node.spec.public_ties.div_ceil(32) as usize * 4;
        let mut public = public.as_mut_slice();
        let mut private = private.as_mut_slice();
        for group in &mut groups {
            let (rows, tail) = public.split_at_mut(public.len().min(64 * stride));
            public = tail;
            let (hints, tail) = private.split_at_mut(node.routed);
            private = tail;
            group[k] = (rows, hints);
        }
    }
    let scratch = || {
        let mut bits = vec![
            0;
            nodes
                .iter()
                .map(|node| node.spec.num_wires as usize)
                .max()
                .unwrap()
        ];
        bits[1] = !0;
        let outputs: Vec<_> = nodes
            .iter()
            .map(|node| vec![0; node.outputs.len()])
            .collect();
        (bits, outputs)
    };
    groups
        .into_par_iter()
        .enumerate()
        .with_min_len(4)
        .for_each_init(scratch, |(bits, outputs), (group, buffers)| {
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
                    for (src, dst, offset, width) in EDGES {
                        if k == dst {
                            private[offset..offset + width].copy_from_slice(&outputs[src][..width]);
                        }
                    }
                    private
                };
                nodes[k].evaluate(input, public, bits, &mut outputs[k]);
            }
        });
    // Each execution is independent. Strided bindings need no cycle region.
    let mut bindings = Vec::new();
    for (src, dst, offset, width) in EDGES {
        let from = LinkPort(src as u16, 0, nodes[src].output_base);
        let to = LinkPort(dst as u16, 0, nodes[dst].input_base + offset as u32);
        crate::copy_rows(&mut bindings, from, to, width as u16, n, 1);
    }
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings,
    });
    for (node, (public, private)) in nodes.into_iter().zip(traces) {
        let width = node.routed;
        let data = (node.spec.public_ties != 0).then_some(public);
        // Convert the strided execution groups once. Subsequent panel
        // requests are contiguous reads within each destination plane.
        let mut planes = Zeroizing::new(vec![0; n.div_ceil(32) * width]);
        if width != 0 {
            Planes::new(0, n, &mut planes).copy_groups(width, &private);
        }
        w.plane_table(node.spec, n, data, planes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::srel::WireLink;
    use spliff_prover::try_prove_relation;
    use spliff_verify::VerifierKey;

    #[test]
    fn private_fanout_and_join_span_batches() -> Result<()> {
        let small = contract("heterogeneous-dag", 3)?;
        let w = contract("heterogeneous-dag", 513)?;
        assert_eq!(w.public_bits, 513 * (136 + 1 + 64));
        assert_eq!(&w.statement[..3 * 17], &small.statement[..3 * 17]);
        let hw = w.srel.hotwire.as_ref().unwrap();
        assert_eq!(
            hw.bindings.len(),
            small.srel.hotwire.as_ref().unwrap().bindings.len()
        );
        assert_eq!(hw.bindings.len(), EDGES.len());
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
                    other => panic!("unexpected binding {other:?}"),
                }
            }
        }
        Ok(())
    }

    // The receiver's row is valid on its own, but its input differs from
    // the sender's output in the first bit of the edge 3 -> 4.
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
            try_prove_relation(&cpu, &w.srel, &w.statement, streams, PrivacyMode::default())
        };
        let streams = w.streams();
        let proof = prove(&streams).unwrap();
        assert!(vk.verify(&w.statement, &proof));
        // Each end of the private input remains canonical locally.
        assert_eq!(w.srel.tables[4].num_hints, 129);
        for bit_idx in [0usize, 128usize] {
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
