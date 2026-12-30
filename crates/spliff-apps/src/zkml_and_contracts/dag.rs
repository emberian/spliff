//! Wide profile from apps/heterogeneous-dag. Lower the same seven Lean
//! descriptors. Every routed port is public at both ends of its edge.
use super::*;
use contracts::public_table;

const NODES: [(&str, &[u8], usize); 7] = [
    (
        "sbpf_alu64",
        include_bytes!("../../fixtures/dag/sbpf_alu64.bin"),
        0,
    ),
    (
        "sbpf_shift64",
        include_bytes!("../../fixtures/dag/sbpf_shift64.bin"),
        64,
    ),
    (
        "fee_rollback",
        include_bytes!("../../fixtures/dag/fee_rollback.bin"),
        64,
    ),
    (
        "votor_quorum",
        include_bytes!("../../fixtures/dag/votor_quorum.bin"),
        4,
    ),
    (
        "bls384_canon",
        include_bytes!("../../fixtures/dag/bls384_canon.bin"),
        129,
    ),
    (
        "simon128",
        include_bytes!("../../fixtures/dag/simon128.bin"),
        128,
    ),
    (
        "rv64im",
        include_bytes!("../../fixtures/dag/rv64im.bin"),
        192,
    ),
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
    exposed: usize,
    outputs: Vec<u32>,
    public: Vec<u8>,
    private: Vec<u64>,
}

// All these descriptors use only linear gates and carry-2 gates. A
// Boolean parity and carry are determined by a single integer equation.
fn lower((name, bytes, exposed): (&str, &[u8], usize)) -> Result<Node> {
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
    let mut spec = public_table(name, (exposed + outs) as u32, (inputs - exposed) as u32);
    let mut wires = vec![0; base + ops];
    wires[1] = 1;
    for i in 0..inputs {
        wires[2 + i] = (2 + i + if i >= exposed { outs } else { 0 }) as u32;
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
    for (i, &o) in outputs.iter().enumerate() {
        linear(&mut spec, [(o, 1), ((2 + exposed + i) as u32, -1)]);
    }
    if matches!(name, "fee_rollback" | "votor_quorum" | "bls384_canon") {
        linear(&mut spec, [(*outputs.last().unwrap(), 1), (1, -1)]);
    }
    Ok(Node {
        spec,
        inputs,
        exposed,
        outputs,
        public: vec![],
        private: vec![],
    })
}

impl Node {
    // Compute public edges for 64 independent executions at a time.
    fn evaluate(&mut self, input: &[u64], lanes: usize) -> Vec<u64> {
        let mut bits = vec![0u64; self.spec.num_wires as usize];
        bits[1] = !0;
        bits[2..2 + self.exposed].copy_from_slice(&input[..self.exposed]);
        let private = &input[self.exposed..];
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
        for (j, &plane) in input[..self.exposed].iter().chain(&output).enumerate() {
            for i in 0..lanes {
                self.public[start + i * stride + j / 8] |= (((plane >> i) & 1) as u8) << (j % 8);
            }
        }
        output
    }
}

pub(super) fn build(w: &mut Witness, n: usize) -> Result<()> {
    let mut nodes = NODES.into_iter().map(lower).collect::<Result<Vec<_>>>()?;
    let mut seed =
        blake3::Hasher::new_derive_key("spliff/heterogeneous-dag/wide/v1").finalize_xof();
    for start in (0..n).step_by(64) {
        let mut output: Vec<Vec<u64>> = vec![];
        for (k, node) in nodes.iter_mut().enumerate() {
            let mut input = vec![0u64; node.inputs];
            for x in &mut input[node.exposed..] {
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
    for Node {
        spec,
        public,
        private,
        ..
    } in nodes
    {
        let width = spec.num_hints as usize;
        w.output_table(spec, n, Some(public), 1, move |i, r| {
            let start = i / 64 * width;
            for x in &private[start..start + width] {
                r.put((x >> (i % 64)) & 1, 1);
            }
        });
    }
    Ok(())
}
