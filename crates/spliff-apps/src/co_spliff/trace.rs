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

    pub(super) fn reset(&mut self, inputs: usize) {
        self.depth.truncate(inputs);
        for layer in &mut self.layers {
            layer.products.clear();
            layer.local.clear();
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
        // Fold only public node identities. In particular, padding the
        // popcount tree with zero wires must cost no shared products.
        if a == b {
            return if and { a } else { ZERO };
        }
        if a == ZERO || b == ZERO {
            return if and { ZERO } else { a.max(b) };
        }
        if and && (a == ONE || b == ONE) {
            return a.max(b);
        }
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

    pub(super) fn majority(&mut self, a: usize, b: usize, c: usize) -> usize {
        if a == b || a == c {
            return a;
        }
        if b == c {
            return b;
        }
        if a == ZERO {
            return self.and(b, c);
        }
        if b == ZERO {
            return self.and(a, c);
        }
        if c == ZERO {
            return self.and(a, b);
        }
        if a == ONE || b == ONE || c == ONE {
            let (x, y) = if a == ONE {
                (b, c)
            } else if b == ONE {
                (a, c)
            } else {
                (a, b)
            };
            let both = self.and(x, y);
            let sum = self.xor(x, y);
            return self.xor(sum, both);
        }
        let x = self.xor(a, b);
        let y = self.xor(a, c);
        let t = self.gate(x, y, true);
        self.xor(a, t)
    }

    pub(super) fn adder(&mut self, a: usize, b: usize, c: usize) -> (usize, usize) {
        // Two copies of a bit contribute just that bit to the carry.
        if a == b {
            return (c, a);
        }
        if a == c {
            return (b, a);
        }
        if b == c {
            return (a, b);
        }
        if a == ZERO || b == ZERO || c == ZERO {
            let (x, y) = if a == ZERO {
                (b, c)
            } else if b == ZERO {
                (a, c)
            } else {
                (a, b)
            };
            return (self.xor(x, y), self.and(x, y));
        }
        let ab = self.xor(a, b);
        let ac = self.xor(a, c);
        let carry = self.and(ab, ac);
        (self.xor(ab, c), self.xor(a, carry))
    }

    fn compile(t: &TableSpec, public_row: Option<&[u8]>) -> Result<Self> {
        if !t.check_schedule() {
            return Err("invalid bit-slice schedule".into());
        }
        let inputs = 2 + t.public_ties as usize;
        let mut w = vec![0; t.num_wires as usize];
        for (i, dst) in w[..inputs].iter_mut().enumerate() {
            *dst = i;
        }
        // Specialize single-row public ties before scheduling products.
        // All parties have the same statement. No hint enters this pass.
        if let Some(row) = public_row {
            for (i, dst) in w[2..inputs].iter_mut().enumerate() {
                *dst = usize::from(bit(row, i));
            }
        }
        let hint_base = if public_row.is_some() { 2 } else { inputs };
        let mut plan = Self::new(hint_base + t.num_hints as usize);
        for op in &t.forward_schedule {
            let get = |i: u32| w[i as usize];
            match *op {
                Hint { dst, hint_idx } => w[dst as usize] = hint_base + hint_idx as usize,
                Xor { dst, a, b } => w[dst as usize] = plan.xor(get(a), get(b)),
                Not { dst, a } => w[dst as usize] = plan.xor(1, get(a)),
                And { dst, a, b } => w[dst as usize] = plan.gate(get(a), get(b), true),
                Maj3 { dst, a, b, c } => w[dst as usize] = plan.majority(get(a), get(b), get(c)),
                PopCount { dst, ref inputs } => {
                    let bits = spliff_core::srel::popcount_planes(inputs, 0, get, |a, b, c| {
                        plan.adder(a, b, c)
                    });
                    let n = spliff_core::srel::popcount_width(inputs.len()).unwrap();
                    w[dst as usize..][..n].copy_from_slice(&bits[..n]);
                }
                SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs,
                } => {
                    let [a, b, c, d, e, f, g] = inputs.map(get);
                    // Three doubled inputs contribute 2(a+c+e). The
                    // seventh bit is precisely the discarded remainder.
                    let (lo, hi) = if a == b && c == d && e == f {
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

#[cfg(test)]
#[test]
fn padded_and_repeated_popcount_inputs_need_no_products() -> Result<()> {
    let mut t = crate::table("padded-count", 1);
    let mut builder = crate::Builder::new(&mut t);
    let twice = builder.popcount(&[2, 2]);
    let mut inputs = [0; 16];
    inputs[0] = 2;
    let padded = builder.popcount(&inputs);
    let plan = Plan::compile(&t, None)?;
    assert_eq!(plan.and_gates(), 0);
    let nodes = |r: std::ops::Range<u32>| &plan.outputs[r.start as usize..r.end as usize];
    assert_eq!(nodes(twice), &[0, 2, 0, 0]);
    assert_eq!(nodes(padded), &[2, 0, 0, 0, 0]);
    Ok(())
}

pub(super) fn bit(bytes: &[u8], i: usize) -> u8 {
    (bytes[i / 8] >> (i % 8)) & 1
}

fn word(bytes: &[u8], offset: usize, len: usize) -> u64 {
    if len == 1 {
        return u64::from(bit(bytes, offset));
    }
    let shift = offset % 8;
    let src = &bytes[offset / 8..];
    if shift == 0 {
        match len {
            64 => return u64::from_le_bytes(src[..8].try_into().unwrap()),
            32 => return u32::from_le_bytes(src[..4].try_into().unwrap()).into(),
            _ => {}
        }
    }
    let mut buf = [0; 8];
    let n = src.len().min(8);
    buf[..n].copy_from_slice(&src[..n]);
    let mut value = u64::from_le_bytes(buf) >> shift;
    if shift + len > 64 {
        value |= u64::from(src[8]) << (64 - shift);
    }
    value & (u64::MAX >> (64 - len))
}

// Tiles may arrive out of row order. Preserve both boundary bytes.
fn put(bytes: &mut [u8], offset: usize, len: usize, value: u64) {
    let shift = offset % 8;
    let dst = &mut bytes[offset / 8..];
    if shift == 0 && (len == 64 || len == 32) {
        dst[..len / 8].copy_from_slice(&value.to_le_bytes()[..len / 8]);
        return;
    }
    if len == 1 {
        dst[0] = (dst[0] & !(1 << shift)) | ((value as u8 & 1) << shift);
        return;
    }
    let value = value & (u64::MAX >> (64 - len));
    let end = shift + len;
    let n = end.div_ceil(8);
    let first = dst[0] & ((1 << shift) - 1);
    let last = if end.is_multiple_of(8) {
        0
    } else {
        dst[n - 1] & (u8::MAX << (end % 8))
    };
    let buf = (value << shift).to_le_bytes();
    dst[..n.min(8)].copy_from_slice(&buf[..n.min(8)]);
    if n == 9 {
        dst[8] = (value >> (64 - shift)) as u8;
    }
    dst[0] |= first;
    dst[n - 1] |= last;
}

pub(super) type Plane = Pair<u64>;

#[cfg(test)]
#[test]
fn packed_tiles_match_dense_bits() {
    for width in 1usize..=71 {
        for rows in [1usize, 31, 32, 33, 65] {
            let mut planes = vec![[0; 2]; width * rows.div_ceil(64)];
            let mut src = vec![0; (rows * width).div_ceil(8)];
            for (i, byte) in src.iter_mut().enumerate() {
                *byte = (i * 37 + 111) as u8;
            }
            unpack_rows(&src, rows, width, &mut planes, 1);
            let mut out = vec![0; src.len()];
            pack_rows(&mut out, rows, width, |i, k| {
                (planes[i * rows.div_ceil(64) + k / 2][1] >> (32 * (k % 2))) as u32
            });
            for i in 0..rows * width {
                assert_eq!(bit(&src, i), bit(&out, i));
            }
        }
    }
}

// Each 32-row tile starts on a byte boundary even for odd row widths.
pub(super) fn pack_rows(
    out: &mut [u8],
    rows: usize,
    width: usize,
    load: impl Fn(usize, usize) -> u32,
) {
    if rows == 1 {
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = (0..(width - 8 * i).min(8))
                .fold(0, |v, j| v | ((load(8 * i + j, 0) as u8 & 1) << j));
        }
        return;
    }
    for (k, r) in (0..rows).step_by(32).enumerate() {
        let live = (rows - r).min(32);
        for j in (0..width).step_by(64) {
            let bits = (width - j).min(64);
            let mut tile = [0; 32];
            for (i, dst) in tile.iter_mut().take(bits).enumerate() {
                *dst = u64::from(load(j + i, k));
            }
            for (i, dst) in tile.iter_mut().take(bits.saturating_sub(32)).enumerate() {
                *dst |= u64::from(load(j + 32 + i, k)) << 32;
            }
            crate::planes::transpose_pair(&mut tile);
            for (i, &v) in tile[..live].iter().enumerate() {
                put(out, (r + i) * width + j, bits, v);
            }
        }
    }
}

pub(super) fn unpack_rows(src: &[u8], rows: usize, width: usize, dst: &mut [Plane], h: usize) {
    unpack_prefix(src, rows, width, rows * width, dst, h)
}

/// The last partial input ring is zero-extended even when the unused
/// high bits in the owner's last byte are random.
pub(super) fn unpack_prefix(
    src: &[u8],
    rows: usize,
    width: usize,
    valid: usize,
    dst: &mut [Plane],
    h: usize,
) {
    if rows == 1 {
        for (i, v) in dst[..valid].iter_mut().enumerate() {
            v[h] = bit(src, i).into();
        }
        return;
    }
    let pitch = rows.div_ceil(64);
    for r in (0..rows).step_by(32) {
        let live = (rows - r).min(32);
        for j in (0..width).step_by(64) {
            let bits = (width - j).min(64);
            let mut tile = [0; 32];
            for (i, v) in tile[..live].iter_mut().enumerate() {
                let offset = (r + i) * width + j;
                if offset < valid {
                    *v = word(src, offset, bits.min(valid - offset));
                }
            }
            crate::planes::transpose_pair(&mut tile);
            for (i, &v) in tile.iter().take(bits).enumerate() {
                dst[(j + i) * pitch + r / 64][h] |= (v & 0xffff_ffff) << (r % 64);
            }
            for (i, &v) in tile.iter().take(bits.saturating_sub(32)).enumerate() {
                dst[(j + 32 + i) * pitch + r / 64][h] |= (v >> 32) << (r % 64);
            }
        }
    }
}

/// One reusable pair of edge buffers per party. The left mask becomes the
/// outgoing packet. Only live bits are sent, including on a partial word.
#[derive(Default, Zeroize)]
pub(super) struct Circuit {
    pub nodes: Vec<Plane>,
    packet: Vec<u8>,
    right: Vec<u8>,
}

impl Circuit {
    fn products(&mut self, state: &mut PartyState, layer: &Layer, rows: usize) {
        let n = (rows * layer.products.len()).div_ceil(8);
        let left = &mut self.packet[..n];
        let right = &mut self.right[..n];
        state.coins[0].fill(left);
        state.coins[1].fill(right);
        let pitch = rows.div_ceil(64);
        // Eight products (or fewer whole planes) per byte for narrow
        // batches. For unaligned widths, read both masks before overwriting.
        for (i, &[dst, a, b]) in layer.products.iter().enumerate() {
            for j in 0..pitch {
                let [x, u] = self.nodes[a * pitch + j];
                let [y, v] = self.nodes[b * pitch + j];
                let start = i * rows + 64 * j;
                let len = (rows - 64 * j).min(64);
                let share =
                    (x & (y ^ v)) ^ (u & y) ^ word(left, start, len) ^ word(right, start, len);
                self.nodes[dst * pitch + j][0] = share;
                put(left, start, len, share);
            }
        }
        if !(rows * layer.products.len()).is_multiple_of(8) {
            left[n - 1] &= (1 << (rows * layer.products.len() % 8)) - 1;
        }
    }

    fn finish_layer(nodes: &mut [Plane], layer: &Layer, rows: usize, received: &[u8]) {
        let pitch = rows.div_ceil(64);
        for (i, &[dst, ..]) in layer.products.iter().enumerate() {
            for j in 0..pitch {
                nodes[dst * pitch + j][1] =
                    word(received, i * rows + 64 * j, (rows - 64 * j).min(64));
            }
        }
        for &[dst, a, b] in &layer.local {
            for j in 0..pitch {
                nodes[dst * pitch + j] =
                    array::from_fn(|h| nodes[a * pitch + j][h] ^ nodes[b * pitch + j][h]);
            }
        }
    }
}

/// Each plane holds 64 independent rows per word. Layer scratch is sized
/// once for the widest exchange and reused at every multiplicative depth.
pub(super) fn run(
    plan: &Plan,
    mut states: Three<&mut PartyState>,
    parties: &mut Three<Circuit>,
    rows: usize,
    channel: &mut ChannelStats,
) -> Result<()> {
    let size = plan.nodes() * rows.div_ceil(64);
    let max = plan.layers.iter().map(|l| l.products.len()).max().unwrap();
    let bytes = (max * rows).div_ceil(8);
    for p in parties.iter_mut() {
        if p.nodes.len() < size {
            p.nodes.resize(size, [0; 2]);
        }
        if p.packet.len() < bytes {
            p.packet.resize(bytes, 0);
            p.right.resize(bytes, 0);
        }
    }
    for layer in &plan.layers {
        let parallel = (layer.products.len() + layer.local.len()) * rows.div_ceil(64) >= 4096;
        let n = (layer.products.len() * rows).div_ceil(8);
        if n != 0 {
            let jobs = zip_parties(parties.each_mut(), states.each_mut());
            map_parties(jobs, parallel, |(p, s)| p.products(s, layer, rows));
        }
        let [a, b, c] = &mut *parties;
        let mut received = [&a.packet[..n], &b.packet[..n], &c.packet[..n]];
        if n != 0 {
            received = channel.exchange(received);
        }
        let jobs = zip_parties([&mut a.nodes, &mut b.nodes, &mut c.nodes], received);
        map_parties(jobs, parallel, |(nodes, msg)| {
            Circuit::finish_layer(nodes, layer, rows, msg)
        });
        // In-process consistency check. Matching replicas alone would
        // accept a corrupted AND sent identically to both holders. The
        // XOR of the three local residuals must cancel the edge pads.
        let pitch = rows.div_ceil(64);
        for &[dst, a, b] in &layer.products {
            for j in 0..pitch {
                let mut residual = 0;
                for i in 0..3 {
                    let nodes = &parties[i].nodes;
                    let [x, u] = nodes[a * pitch + j];
                    let [y, v] = nodes[b * pitch + j];
                    let [z, next] = nodes[dst * pitch + j];
                    if next != parties[(i + 1) % 3].nodes[dst * pitch + j][0] {
                        return Err("REP3 cheating: inconsistent AND replicas".into());
                    }
                    residual ^= z ^ (x & (y ^ v)) ^ (u & y);
                }
                if residual != 0 {
                    return Err("REP3 cheating: invalid AND contribution".into());
                }
            }
        }
    }
    Ok(())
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
    for i in 0..3 {
        if hints[i].bits[1] != hints[(i + 1) % 3].bits[0] {
            return Err("REP3 cheating: inconsistent input replicas".into());
        }
    }
    let plan = Plan::compile(t, (rows == 1).then_some(statement))?;
    let pitch = rows.div_ceil(64);
    let width = plan.outputs.len();
    let output_bytes = width.checked_mul(rows).ok_or("output size")?.div_ceil(8);
    plan.nodes().checked_mul(rows).ok_or("trace size")?;
    std::alloc::Layout::array::<Plane>(plan.nodes() * pitch)?;
    traffic.owner_bytes = 6 * len;
    let mut states = PartyState::setup(&mut traffic.setup)?;
    let mut parties = Zeroizing::new(array::from_fn(|id| {
        let mut nodes = vec![[0; 2]; plan.nodes() * pitch];
        for (h, component) in hints[id].bits.iter().enumerate() {
            if (id + h).is_multiple_of(3) {
                for (k, node) in nodes[pitch..2 * pitch].iter_mut().enumerate() {
                    node[h] = u64::MAX >> (64 - (rows - 64 * k).min(64));
                }
                if rows > 1 {
                    unpack_rows(statement, rows, pt, &mut nodes[2 * pitch..], h);
                }
            }
            let hint_base = if rows == 1 { 2 } else { 2 + pt };
            unpack_rows(component, rows, nh, &mut nodes[hint_base * pitch..], h);
        }
        Circuit {
            nodes,
            ..Circuit::default()
        }
    }));
    run(
        &plan,
        states.each_mut(),
        &mut parties,
        rows,
        &mut traffic.gates,
    )?;
    Ok(states.map(|state| {
        let nodes = &parties[state.id].nodes;
        let shares = array::from_fn(|h| {
            let mut out = vec![0; output_bytes];
            pack_rows(&mut out, rows, width, |i, k| {
                (nodes[plan.outputs[i] * pitch + k / 2][h] >> (32 * (k % 2))) as u32
            });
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

/// Party i holds components i and i+1 in both domains.
#[derive(Zeroize)]
pub(super) struct DaBits {
    pub bits: Pair<Vec<u8>>,
    pub field: Vec<u8>,
    replica: Vec<u8>,
}

impl DaBits {
    pub fn new(n: usize) -> Zeroizing<Three<Self>> {
        Zeroizing::new(array::from_fn(|_| Self {
            bits: array::from_fn(|_| vec![0; n.div_ceil(8)]),
            field: vec![0; 8 * n],
            replica: vec![0; 8 * n],
        }))
    }
}

// For S = r0+r1+r2 and Q = r0*r1+r1*r2+r2*r0, the parity is
// S - 2Q + 4*r0*r1*r2. Compute the triple product as Q*(S-2)/3
// with one replicated multiplication. Every party contributes one
// adjacent pair and fresh edge pads at both steps.
pub(super) fn dabits(
    mut states: Three<&mut PartyState>,
    d: &mut Three<DaBits>,
    channel: &mut ChannelStats,
) -> Result<()> {
    const FOUR_THIRDS: u64 = mul60(4, pow60(3, P60 - 2));
    let n = d[0].field.len() / 8;
    let parallel = n >= 4096;
    let jobs = zip_parties(states.each_mut(), d.each_mut());
    map_parties(jobs, parallel, |(s, d)| {
        for (rng, dst) in s.coins.iter_mut().zip(&mut d.bits) {
            rng.fill(dst);
        }
        let [a, b] = &d.bits;
        s.mask_into(
            &mut d.replica,
            (0..n).map(|i| u64::from(bit(a, i) & bit(b, i))),
        );
    });
    for i in 0..3 {
        if d[i].bits[1] != d[(i + 1) % 3].bits[0] {
            return Err("REP3 cheating: inconsistent daBit replicas".into());
        }
    }
    let [a, b, c] = d;
    let pairs = [a.replica.as_slice(), b.replica.as_slice(), c.replica.as_slice()];
    let incoming = channel.exchange(pairs);
    let dst = [
        (&a.bits, &mut a.field),
        (&b.bits, &mut b.field),
        (&c.bits, &mut c.field),
    ];
    map_parties(zip_parties(states, dst), parallel, |(s, (r, dst))| {
        let q = fields(pairs[s.id]).zip(fields(incoming[s.id]));
        s.mask_into(dst, q.enumerate().map(|(i, (p, next))| {
            let x = u64::from(bit(&r[0], i));
            let y = u64::from(bit(&r[1], i));
            let twice = add60(p, p);
            let product = add60(mul60(p, x + y), mul60(next, x));
            add60(sub60(x, twice), mul60(FOUR_THIRDS, sub60(product, twice)))
        }));
    });
    #[cfg(test)]
    if tests::FAULT.get() == tests::Fault::Half {
        // Inject a non-bit immediately before the replication exchange.
        d[0].field[..8].copy_from_slice(&((P60 + 1) / 2).to_le_bytes());
    }
    let [a, b, c] = d;
    let incoming = channel.exchange([&a.field, &b.field, &c.field]);
    for (dst, src) in [&mut a.replica, &mut b.replica, &mut c.replica].into_iter().zip(incoming) {
        dst.copy_from_slice(src);
    }
    check_dabits(d)
}

// The simulator checks only zero residuals, without opening either mask.
// a(1-a) checks bitness. For S in 0..=3 the independent equation
// S(S-2) + a(3-2S) = 0 selects precisely a = S mod 2. Expand products
// into the three local REP3 contributions before summing.
fn check_dabits(d: &Three<DaBits>) -> Result<()> {
    for i in 0..3 {
        if d[i].replica != d[(i + 1) % 3].field {
            return Err("REP3 cheating: inconsistent field replicas".into());
        }
    }
    let mut shares = d.each_ref().map(|p| fields(&p.field).zip(fields(&p.replica)));
    for i in 0..d[0].field.len() / 8 {
        let (mut bitness, mut parity) = (0, 0);
        for (p, words) in d.iter().zip(&mut shares) {
            let (a, b) = words.next().unwrap();
            if a >= P60 || b >= P60 {
                return Err("REP3 cheating: noncanonical daBit".into());
            }
            let x = u64::from(bit(&p.bits[0], i));
            let y = u64::from(bit(&p.bits[1], i));
            bitness = add60(bitness, mul60(a, sub60(1, add60(a, add60(b, b)))));
            let cross = add60(mul60(a, x + y), mul60(b, x));
            let local = add60(sub60(2 * x * y, x), mul60(3, a));
            parity = add60(parity, sub60(local, add60(cross, cross)));
        }
        if bitness != 0 || parity != 0 {
            return Err("REP3 cheating: daBit bitness or parity mismatch".into());
        }
    }
    Ok(())
}

/// Send the missing masked Boolean
/// component cyclically. The incoming buffer becomes the clear XOR mask.
pub(super) fn convert(
    mut parties: Three<Binary>,
    n: usize,
    traffic: &mut Traffic,
) -> Result<Three<Arithmetic>> {
    let len = n.div_ceil(8);
    let mut d = DaBits::new(n);
    dabits(
        parties.each_mut().map(|p| &mut p.state),
        &mut d,
        &mut traffic.setup,
    )?;
    let mut received = traffic
        .conversion
        .exchange(array::from_fn(|id| {
            (0..len)
                .map(|i| parties[id].shares[1][i] ^ d[id].bits[1][i])
                .collect::<Vec<_>>()
        }))
        .into_iter();
    Ok(parties.map(|p| {
        let id = p.state.id;
        let mut clear = Zeroizing::new(received.next().unwrap());
        for (i, dst) in clear.iter_mut().enumerate() {
            *dst ^= p.shares[0][i] ^ d[id].bits[0][i] ^ p.shares[1][i] ^ d[id].bits[1][i];
        }
        let components = [d[id].field.as_slice(), d[id].replica.as_slice()];
        let x = array::from_fn(|h| {
            let one = u64::from((id + h).is_multiple_of(3));
            fields(components[h])
                .enumerate()
                .map(|(i, v)| {
                    let complement = sub60(one, v);
                    let mask = 0u64.wrapping_sub(u64::from(bit(&clear, i)));
                    (v ^ ((v ^ complement) & mask)) as i64
                })
                .collect()
        });
        Arithmetic {
            state: p.state,
            x,
            bits: p.shares,
        }
    }))
}
