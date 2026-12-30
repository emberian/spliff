use super::*;
use spliff_core::BitSliceOp::*;

// Version every write, including recycled scratch wires. This lets
// independent gates at the same multiplicative depth share one packet.
#[derive(Default)]
struct Layer {
    products: Vec<[usize; 3]>,
    local: Vec<[usize; 3]>,
}

pub(super) struct Plan {
    depth: Vec<usize>,
    layers: Vec<Layer>,
    outputs: Vec<usize>,
}

/// Constant nodes of every plan.
pub(super) const ZERO: usize = 0;
pub(super) const ONE: usize = 1;

impl Plan {
    /// Nodes `0..inputs` are loaded by the caller. Nodes 0 and 1 are the
    /// constants zero and one.
    pub(super) fn new(inputs: usize) -> Self {
        Self {
            depth: vec![0; inputs],
            layers: vec![Layer::default()],
            outputs: vec![],
        }
    }

    pub(super) fn nodes(&self) -> usize {
        self.depth.len()
    }

    #[cfg(test)]
    pub(super) fn and_gates(&self) -> usize {
        self.layers.iter().map(|l| l.products.len()).sum()
    }

    pub(super) fn and(&mut self, a: usize, b: usize) -> usize {
        self.gate(a, b, true)
    }

    pub(super) fn not(&mut self, a: usize) -> usize {
        self.xor(ONE, a)
    }

    /// Balanced conjunction. The empty conjunction is the constant one.
    pub(super) fn all(&mut self, nodes: &[usize]) -> usize {
        match nodes {
            [] => ONE,
            [a] => *a,
            _ => {
                let (l, r) = nodes.split_at(nodes.len() / 2);
                let (l, r) = (self.all(l), self.all(r));
                self.and(l, r)
            }
        }
    }

    fn gate(&mut self, a: usize, b: usize, and: bool) -> usize {
        let d = self.depth[a].max(self.depth[b]) + usize::from(and);
        let out = self.depth.len();
        self.depth.push(d);
        if d == self.layers.len() {
            self.layers.push(Layer::default());
        }
        let layer = &mut self.layers[d];
        if and {
            &mut layer.products
        } else {
            &mut layer.local
        }
        .push([out, a, b]);
        out
    }

    pub(super) fn xor(&mut self, a: usize, b: usize) -> usize {
        self.gate(a, b, false)
    }

    fn majority(&mut self, a: usize, b: usize, c: usize) -> usize {
        let x = self.xor(a, b);
        let y = self.xor(a, c);
        let t = self.gate(x, y, true);
        self.xor(a, t)
    }

    pub(super) fn adder(&mut self, a: usize, b: usize, c: usize) -> (usize, usize) {
        let ab = self.xor(a, b);
        (self.xor(ab, c), self.majority(a, b, c))
    }

    fn compile(t: &TableSpec) -> Result<Self> {
        if !t.check_schedule() {
            return Err("invalid bit-slice schedule".into());
        }
        let inputs = 2 + t.public_ties as usize;
        let mut w = vec![0; t.num_wires as usize];
        for (i, dst) in w[..inputs].iter_mut().enumerate() {
            *dst = i;
        }
        let mut plan = Self::new(inputs + t.num_hints as usize);
        for op in &t.forward_schedule {
            let get = |i: u32| w[i as usize];
            match *op {
                Hint { dst, hint_idx } => w[dst as usize] = inputs + hint_idx as usize,
                Xor { dst, a, b } => w[dst as usize] = plan.xor(get(a), get(b)),
                Not { dst, a } => w[dst as usize] = plan.xor(1, get(a)),
                And { dst, a, b } => w[dst as usize] = plan.gate(get(a), get(b), true),
                Maj3 { dst, a, b, c } => w[dst as usize] = plan.majority(get(a), get(b), get(c)),
                PopCount { dst, ref inputs } => {
                    let bits = spliff_core::srel::popcount_planes(
                        inputs, 0, get, |a, b, c| plan.adder(a, b, c),
                    );
                    let n = spliff_core::srel::popcount_width(inputs.len()).unwrap();
                    w[dst as usize..][..n].copy_from_slice(&bits[..n]);
                }
                SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs,
                } => {
                    let [a, b, c, d, e, f, g] = inputs.map(get);
                    // Doubled inputs encode an ordinary full adder.
                    // General SkipAdd returns bits 1 and 2 of a 7-bit count.
                    let (lo, hi) = if a == b && c == d && e == f && g == 0 {
                        plan.adder(a, c, e)
                    } else {
                        let (u, x) = plan.adder(a, b, c);
                        let (v, y) = plan.adder(d, e, f);
                        let z = plan.majority(u, v, g);
                        plan.adder(x, y, z)
                    };
                    w[dst_lo as usize] = lo;
                    w[dst_hi as usize] = hi;
                }
            }
        }
        plan.outputs = w;
        Ok(plan)
    }
}

pub(super) fn bit(bytes: &[u8], i: usize) -> u8 {
    (bytes[i / 8] >> (i % 8)) & 1
}

fn word(bytes: &[u8], offset: usize, len: usize) -> u64 {
    (0..len).fold(0, |a, i| a | (u64::from(bit(bytes, offset + i)) << i))
}

fn put(bytes: &mut [u8], offset: usize, len: usize, value: u64) {
    for i in 0..len {
        bytes[(offset + i) / 8] |= ((value >> i) as u8 & 1) << ((offset + i) % 8);
    }
}

pub(super) type Plane = Pair<u64>;

struct Circuit<'a> {
    state: &'a mut PartyState,
    nodes: Vec<Plane>,
}

impl Circuit<'_> {
    fn products(&mut self, layer: &Layer, rows: usize) -> Vec<u8> {
        let n = (rows * layer.products.len()).div_ceil(8);
        let [left, right] = self.state.random(n);
        let mut packet = vec![0; n];
        let pitch = rows.div_ceil(64);
        for (i, &[dst, a, b]) in layer.products.iter().enumerate() {
            for j in 0..pitch {
                let [x, u] = self.nodes[a * pitch + j];
                let [y, v] = self.nodes[b * pitch + j];
                let start = i * rows + 64 * j;
                let len = (rows - 64 * j).min(64);
                let mask = word(&left, start, len) ^ word(&right, start, len);
                let share = (x & y) ^ (x & v) ^ (u & y) ^ mask;
                self.nodes[dst * pitch + j][0] = share;
                put(&mut packet, start, len, share);
            }
        }
        packet
    }

    fn finish_layer(&mut self, layer: &Layer, rows: usize, received: &[u8]) {
        let pitch = rows.div_ceil(64);
        for (i, &[dst, ..]) in layer.products.iter().enumerate() {
            for j in 0..pitch {
                self.nodes[dst * pitch + j][1] =
                    word(received, i * rows + 64 * j, (rows - 64 * j).min(64));
            }
        }
        for &[dst, a, b] in &layer.local {
            for j in 0..pitch {
                self.nodes[dst * pitch + j] =
                    array::from_fn(|h| self.nodes[a * pitch + j][h] ^ self.nodes[b * pitch + j][h]);
            }
        }
    }
}

/// Evaluate a plan on replicated XOR shares, bit-sliced over `rows`.
/// `inputs[p]` holds party p's two components of the first nodes, one
/// plane of `rows.div_ceil(64)` words per node. Every nonlinear layer is
/// one exchange on `channel`. Returns every node of every party.
pub(super) fn run(
    plan: &Plan,
    states: Three<&mut PartyState>,
    inputs: Three<Vec<Plane>>,
    rows: usize,
    channel: &mut ChannelStats,
) -> Three<Vec<Plane>> {
    let size = plan.nodes() * rows.div_ceil(64);
    let mut inputs = inputs.into_iter();
    let mut parties = states.map(|state| {
        let mut nodes = inputs.next().unwrap();
        nodes.resize(size, [0; 2]);
        Circuit { state, nodes }
    });
    for layer in &plan.layers {
        let messages = if layer.products.is_empty() {
            Default::default()
        } else {
            channel.exchange(parties.each_mut().map(|p| p.products(layer, rows)))
        };
        for (p, msg) in parties.iter_mut().zip(messages) {
            p.finish_layer(layer, rows, &msg);
        }
    }
    parties.map(|p| p.nodes)
}

pub(super) struct Binary {
    pub state: PartyState,
    pub shares: Pair<Vec<u8>>,
}

pub(super) fn evaluate(
    t: &TableSpec,
    statement: &[u8],
    hints: Three<HintShare>,
    traffic: &mut Traffic,
) -> Result<Three<Binary>> {
    let plan = Plan::compile(t)?;
    let rows = hints[0].rows;
    let nh = t.num_hints as usize;
    let pt = t.public_ties as usize;
    let len = rows.checked_mul(nh).ok_or("hint size")?.div_ceil(8);
    if rows == 0
        || rows.checked_mul(pt).ok_or("public size")?.div_ceil(8) > statement.len()
        || hints
            .iter()
            .any(|h| h.rows != rows || h.bits.iter().any(|b| b.len() != len))
    {
        return Err("invalid REP3 input layout".into());
    }
    let pitch = rows.div_ceil(64);
    let inputs = 2 + pt + nh;
    inputs.checked_mul(pitch).ok_or("trace size")?;
    plan.depth.len().checked_mul(pitch).ok_or("trace size")?;
    traffic.owner_bytes = 6 * len;
    let mut states = PartyState::setup(&mut traffic.setup)?;
    let loaded = array::from_fn(|id| {
        let mut nodes = vec![[0; 2]; inputs * pitch];
        for (h, component) in hints[id].bits.iter().enumerate() {
            for r in 0..rows {
                let mut load =
                    |i: usize, b: u8| nodes[i * pitch + r / 64][h] |= u64::from(b) << (r % 64);
                if (id + h).is_multiple_of(3) {
                    load(ONE, 1);
                    for j in 0..pt {
                        load(2 + j, bit(statement, r * pt + j));
                    }
                }
                for j in 0..nh {
                    load(2 + pt + j, bit(component, r * nh + j));
                }
            }
        }
        nodes
    });
    let nodes = run(&plan, states.each_mut(), loaded, rows, &mut traffic.gates);
    let mut nodes = nodes.into_iter();
    Ok(states.map(|state| {
        let nodes = nodes.next().unwrap();
        let width = plan.outputs.len();
        let shares = array::from_fn(|h| {
            let mut out = vec![0; (width * rows).div_ceil(8)];
            for r in 0..rows {
                for (i, &src) in plan.outputs.iter().enumerate() {
                    put(
                        &mut out,
                        r * width + i,
                        1,
                        nodes[src * pitch + r / 64][h] >> (r % 64),
                    );
                }
            }
            out
        });
        Binary { state, shares }
    }))
}

/// Run the full shared schedule for a relation too large for a direct
/// receipt. Output shares are bit-packed in row-major order.
pub fn trace_rep3(
    t: &TableSpec,
    statement: &[u8],
    hints: Three<HintShare>,
) -> Result<(Three<Pair<Vec<u8>>>, Traffic)> {
    let mut traffic = Traffic::default();
    let result = evaluate(t, statement, hints, &mut traffic)?;
    Ok((result.map(|b| b.shares), traffic))
}

pub(super) struct Arithmetic {
    pub state: PartyState,
    pub x: Pair<Vec<i64>>,
    /// The same wires as replicated XOR shares, bit-packed.
    pub bits: Pair<Vec<u8>>,
}

/// Random bits nobody knows, shared in both domains. Party p holds
/// components p and p+1 of each sharing.
pub(super) struct DaBits {
    pub bits: Pair<Vec<u8>>,
    pub field: Pair<Vec<u64>>,
}

// Each edge contributes a random Boolean component. Convert r0 XOR r1,
// then XOR with r2 using a+b-2ab in the field. The first product belongs
// to party 0. The second splits over parties 1,2. Both resharing packets
// have one field word per bit, with no dealer.
pub(super) fn dabits(
    mut states: Three<&mut PartyState>,
    n: usize,
    channel: &mut ChannelStats,
) -> Three<DaBits> {
    let len = n.div_ceil(8);
    let r = states.each_mut().map(|s| s.random(len));
    let first = states.each_mut().map(|s| {
        let id = s.id;
        let [a, b] = &r[id];
        s.masked((0..n).map(|i| u64::from((bit(a, i) ^ bit(b, i)) * u8::from(id == 0))))
    });
    let incoming = channel.exchange(first.clone());
    let second = states.each_mut().map(|s| {
        let id = s.id;
        s.masked(
            fields(&first[id])
                .zip(fields(&incoming[id]))
                .enumerate()
                .map(|(i, (a, b))| {
                    // Party 1 holds a1,a2 and r2. Party 2 holds a2,a0 and r2.
                    let (x, c) = match id {
                        0 => return 0,
                        1 => (add60(a, b), u64::from(bit(&r[id][1], i))),
                        _ => (b, u64::from(bit(&r[id][0], i))),
                    };
                    let product = mul60(x, c);
                    sub60(
                        add60(x, if id == 1 { c } else { 0 }),
                        add60(product, product),
                    )
                }),
        )
    });
    let replicas = channel.exchange(second.clone());
    let mut r = r.into_iter();
    array::from_fn(|id| DaBits {
        bits: r.next().unwrap(),
        field: [fields(&second[id]).collect(), fields(&replicas[id]).collect()],
    })
}

/// Offline daBits, then one cyclic send of the missing (p+2) masked
/// component per party.
pub(super) fn convert(
    mut parties: Three<Binary>,
    n: usize,
    traffic: &mut Traffic,
) -> Three<Arithmetic> {
    let len = n.div_ceil(8);
    let d = dabits(
        parties.each_mut().map(|p| &mut p.state),
        n,
        &mut traffic.setup,
    );
    let received = traffic.conversion.exchange(array::from_fn(|id| {
        (0..len)
            .map(|i| parties[id].shares[1][i] ^ d[id].bits[1][i])
            .collect()
    }));
    let mut d = d.into_iter();
    let mut received = received.into_iter();
    parties.map(|p| {
        let id = p.state.id;
        let (d, received) = (d.next().unwrap(), received.next().unwrap());
        let clear: Vec<_> = (0..len)
            .map(|i| received[i] ^ p.shares[0][i] ^ d.bits[0][i] ^ p.shares[1][i] ^ d.bits[1][i])
            .collect();
        let x = array::from_fn(|h| {
            d.field[h]
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let complement = sub60(u64::from((id + h) % 3 == 0), v);
                    if bit(&clear, i) == 0 {
                        v as i64
                    } else {
                        complement as i64
                    }
                })
                .collect()
        });
        Arithmetic {
            state: p.state,
            x,
            bits: p.shares,
        }
    })
}
