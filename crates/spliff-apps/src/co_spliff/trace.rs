use super::*;
use spliff_core::BitSliceOp::*;

// Version every write, including recycled scratch wires. This lets
// independent gates at the same multiplicative depth share one packet.
#[derive(Default)]
struct Layer {
    products: Vec<[usize; 3]>,
    local: Vec<[usize; 3]>,
}

struct Plan {
    depth: Vec<usize>,
    layers: Vec<Layer>,
    outputs: Vec<usize>,
}

impl Plan {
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

    fn xor(&mut self, a: usize, b: usize) -> usize {
        self.gate(a, b, false)
    }

    fn majority(&mut self, a: usize, b: usize, c: usize) -> usize {
        let x = self.xor(a, b);
        let y = self.xor(a, c);
        let t = self.gate(x, y, true);
        self.xor(a, t)
    }

    fn adder(&mut self, a: usize, b: usize, c: usize) -> (usize, usize) {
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
        let mut plan = Self {
            depth: vec![0; inputs + t.num_hints as usize],
            layers: vec![Layer::default()],
            outputs: vec![],
        };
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

fn bit(bytes: &[u8], i: usize) -> u8 {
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

type Plane = Pair<u64>;

struct Circuit {
    state: PartyState,
    nodes: Vec<Plane>,
}

impl Circuit {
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
    let size = plan.depth.len().checked_mul(pitch).ok_or("trace size")?;
    traffic.owner_bytes = 6 * len;
    let mut parties = PartyState::setup(&mut traffic.setup)?.map(|state| {
        let mut nodes = vec![[0; 2]; size];
        for (h, component) in hints[state.id].bits.iter().enumerate() {
            for r in 0..rows {
                let mut load =
                    |i: usize, b: u8| nodes[i * pitch + r / 64][h] |= u64::from(b) << (r % 64);
                if (state.id + h).is_multiple_of(3) {
                    load(1, 1);
                    for j in 0..pt {
                        load(2 + j, bit(statement, r * pt + j));
                    }
                }
                for j in 0..nh {
                    load(2 + pt + j, bit(component, r * nh + j));
                }
            }
        }
        Circuit { state, nodes }
    });
    for layer in &plan.layers {
        let messages = if layer.products.is_empty() {
            Default::default()
        } else {
            traffic
                .gates
                .exchange(parties.each_mut().map(|p| p.products(layer, rows)))
        };
        for (p, msg) in parties.iter_mut().zip(messages) {
            p.finish_layer(layer, rows, &msg);
        }
    }
    Ok(parties.map(|p| {
        let width = plan.outputs.len();
        let shares = array::from_fn(|h| {
            let mut out = vec![0; (width * rows).div_ceil(8)];
            for r in 0..rows {
                for (i, &src) in plan.outputs.iter().enumerate() {
                    put(
                        &mut out,
                        r * width + i,
                        1,
                        p.nodes[src * pitch + r / 64][h] >> (r % 64),
                    );
                }
            }
            out
        });
        Binary {
            state: p.state,
            shares,
        }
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
}

// Offline daBits. Each edge contributes a random Boolean component.
// Convert r0 XOR r1, then XOR with r2 using a+b-2ab in the field. The
// first product belongs to party 0. The second splits over parties 1,2.
// Both resharing packets have one field word per bit, with no dealer.
pub(super) fn convert(
    mut parties: Three<Binary>,
    n: usize,
    traffic: &mut Traffic,
) -> Three<Arithmetic> {
    let len = n.div_ceil(8);
    let r = parties.each_mut().map(|p| p.state.random(len));
    let first = parties.each_mut().map(|p| {
        let id = p.state.id;
        let [a, b] = &r[id];
        p.state
            .masked((0..n).map(|i| u64::from((bit(a, i) ^ bit(b, i)) * u8::from(id == 0))))
    });
    let incoming = traffic.setup.exchange(first.clone());
    let second = parties.each_mut().map(|p| {
        let id = p.state.id;
        p.state.masked(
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
    let replicas = traffic.setup.exchange(second.clone());
    // One cyclic send of the missing (p+2) masked component per party.
    let received = traffic.conversion.exchange(parties.each_ref().map(|p| {
        (0..len)
            .map(|i| p.shares[1][i] ^ r[p.state.id][1][i])
            .collect()
    }));
    parties.map(|p| {
        let id = p.state.id;
        let clear: Vec<_> = (0..len)
            .map(|i| received[id][i] ^ p.shares[0][i] ^ r[id][0][i] ^ p.shares[1][i] ^ r[id][1][i])
            .collect();
        let x = array::from_fn(|h| {
            let a = if h == 0 { &second[id] } else { &replicas[id] };
            fields(a)
                .enumerate()
                .map(|(i, v)| {
                    let complement = sub60(u64::from((id + h) % 3 == 0), v);
                    if bit(&clear, i) == 0 {
                        v as i64
                    } else {
                        complement as i64
                    }
                })
                .collect()
        });
        Arithmetic { state: p.state, x }
    })
}
