//! A wire is allocated once. Fan-out (including the KV cache, expert inputs
//! and both residual paths) reuses its index. The verifier builds the same
//! one-token template without private values. All bounds use unsigned bits.
#[derive(Clone, Copy, Default, Debug)]
pub struct Wire {
    pub i: u32,
    pub x: i32,
}
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Cell {
    pub start: u32,
    pub bits: u32,
    pub bias: i32,
}
// The two saturation equations from rq share the same right operand.
// The verifier evaluates them with the preceding round equation.
#[derive(Clone, Copy, PartialEq)]
pub enum GateKind {
    Ordinary,
    Round,
    Grouped,
}
pub struct Gate {
    pub linear: u32,
    pub products: u32,
    pub constant: i32,
    pub kind: GateKind,
}
// Each attention row reuses the left vector. For scores the row
// selects a KV token, for context it selects a feature of the value.
pub struct Attention {
    pub scores: bool,
    pub width: usize,
    pub gates: Vec<usize>,
}
pub struct Lookup {
    pub gate: usize,
    pub input: u32,
    pub row: u32,
    pub col: u32,
    pub out: u32,
    pub silu: bool,
}
pub struct Gemm {
    pub matrices: Vec<usize>,
    pub inputs: Vec<Vec<Wire>>,
    pub outputs: Vec<Wire>,
}
pub const BANK_COLS: usize = 16;
pub struct Selection {
    pub id: usize,
    // A flat selector uses one entry per expert and an empty column.
    pub row: Vec<Wire>,
    pub col: Vec<Wire>,
}
pub struct RouteBank {
    pub start: usize,
    pub first: usize,
    pub selector: usize,
    pub gate: usize,
    pub width: usize,
    pub gemm: usize,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Native,
    Prove,
    Verify,
    Values,
}
// Tagged right operands read a KV cell at a fixed earlier (or current)
// token. Tagged linear terms are local softmax terms enabled from token j.
pub const INDEX: u32 = (1 << 24) - 1;
pub fn tagged(i: u32, j: usize) -> u32 {
    assert!(i <= INDEX && j < 128);
    i | (((j + 1) as u32) << 24)
}
pub struct Cone {
    #[cfg(target_arch = "wasm32")]
    pub plan: crate::freivalds_zk::circuit::Plan,
    pub tokens: Vec<usize>,
    pub answers: Vec<usize>,
    pub slack: usize,
    pub time: usize,

    pub mode: Mode,
    pub bits: usize,
    // (first plane, plane count, zero prefix in tokens), from public wiring.
    pub zero_prefixes: Vec<(usize, usize, usize)>,
    pub cells: Vec<Cell>,
    pub values: Vec<i32>,
    pub gates: Vec<Gate>,
    pub linear: Vec<(u32, i32)>,
    pub products: Vec<(u32, u32, i32)>,
    pub attention: Vec<Attention>,
    pub slot: Vec<usize>,
    pub attention_slots: usize,
    pub product_slots: usize,
    pub lookups: Vec<Lookup>,
    pub gemms: Vec<Gemm>,
    pub selections: Vec<u32>,
    pub routed_banks: Vec<RouteBank>,
}
// Public lookup tables, pinned by the model descriptor: SILU_TABLE[i] is
// round(16 v / (1 + e^-v)) and EXP_TABLE[i] is max(1, round(4096 e^(v - 127/16)))
// at v = (i - 128) / 16.
include!("tables.rs");
impl Cone {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            #[cfg(target_arch = "wasm32")]
            plan: Default::default(),
            tokens: vec![],
            answers: vec![],
            slack: 0,
            time: 0,
            bits: 0,
            zero_prefixes: vec![],
            cells: vec![],
            values: vec![],
            gates: vec![],
            linear: vec![],
            products: vec![],
            attention: vec![],
            slot: vec![],
            attention_slots: 0,
            product_slots: 0,
            lookups: vec![],
            gemms: vec![],
            selections: vec![],
            routed_banks: vec![],
        }
    }
    // Place each attention row at a binary boundary so its low
    // equality weights are identical across all rows in the head.
    pub fn layout_products(&mut self) {
        let mut next = 0usize;
        self.slot = vec![usize::MAX; self.gates.len()];
        for head in &self.attention {
            let stride = head.width.next_power_of_two();
            next = next.next_multiple_of(stride);
            for &i in &head.gates {
                self.slot[i] = next;
                next += stride;
            }
        }
        self.attention_slots = next;
        let mut prev = 0;
        for (slot, gate) in self.slot.iter_mut().zip(&self.gates) {
            let end = gate.products as usize;
            if *slot == usize::MAX {
                *slot = next;
                next += end - prev;
            }
            prev = end;
        }
        self.product_slots = next;
    }
    pub fn lanes(&self) -> usize {
        self.tokens.len().next_power_of_two().max(32)
    }
    pub fn record(&self) -> bool {
        matches!(self.mode, Mode::Verify | Mode::Prove)
    }
    pub fn active(&self) -> bool {
        self.mode != Mode::Native
    }
    pub fn alloc(&mut self, x: i32, bits: u8, bias: i32) -> Wire {
        if !self.active() {
            return Wire { i: 0, x };
        }
        if self.mode == Mode::Values {
            assert!((0..1i64 << bits).contains(&(x as i64 + bias as i64)));
            self.values.push(x);
            return Wire { i: 0, x };
        }
        let i = self.cells.len() as u32;
        if self.mode == Mode::Prove {
            assert!(
                (0..1i64 << bits).contains(&(x as i64 + bias as i64)),
                "cell {i}, value {x}, width {bits}, bias {bias}"
            );
            self.values.push(x);
        }
        self.cells.push(Cell {
            start: self.bits as u32,
            bits: bits.into(),
            bias,
        });
        self.bits += bits as usize;
        Wire { i, x }
    }
    pub fn int(&mut self, x: i32, bits: u8) -> Wire {
        self.alloc(x, bits, 1 << (bits - 1))
    }
    pub fn begin_routed(&mut self, selector: Wire, width: usize) {
        self.bits = self.bits.next_multiple_of(256);
        self.routed_banks.push(RouteBank {
            start: self.bits,
            first: self.cells.len(),
            selector: selector.i as usize,
            gate: self.gates.len(),
            width,
            gemm: self.gemms.len(),
        });
    }
    pub fn pack_routed(&self, bits: &mut [u32]) {
        if self.routed_banks.is_empty() {
            return;
        }
        let d = self.lanes();
        for col in &self.routed_banks {
            let at = col.start / 256 * d * 8;
            let blocks = col.width.div_ceil(32);
            let dst = &mut bits[at..][..blocks * d * 8];
            dst.fill(0);
            for (t, row) in self.values.chunks_exact(self.cells.len()).enumerate() {
                let b = row[col.selector];
                for (j, v) in row[col.first..][..col.width].chunks(4).enumerate() {
                    let bytes =
                        std::array::from_fn(|k| v.get(k).map_or(0, |&val| (val + 128 * b) as u8));
                    dst[(j / 8 * d + t) * 8 + j % 8] = u32::from_le_bytes(bytes);
                }
            }
        }
    }
    pub fn mask_routed(&self, act_start_words: usize, mask: &mut [u8]) {
        if self.routed_banks.is_empty() {
            return;
        }
        let d = self.lanes();
        let live_toks = self.tokens.len();
        if live_toks >= d {
            return;
        }
        for col in &self.routed_banks {
            let base_ring = act_start_words / 8 + (col.start / 256) * d;
            for blk in 0..col.width.div_ceil(32) {
                for t in live_toks..d {
                    mask[base_ring + blk * d + t] = 0;
                }
            }
        }
    }
    pub fn report_routed(&self, bits: &[u32], live: Option<&[u8]>) -> bool {
        if self.routed_banks.is_empty() {
            return false;
        }
        let mut rings = 0usize;
        let mut skipped = 0usize;
        let d = self.lanes();
        for col in &self.routed_banks {
            for j in 0..col.width.div_ceil(32) {
                for t in 0..self.tokens.len() {
                    let i = (col.start / 256 + j) * d + t;
                    let skip = match live {
                        Some(mask) => mask[i] == 0,
                        None => bits[i * 8..][..8].iter().all(|&x| x == 0),
                    };
                    rings += 1;
                    skipped += usize::from(skip);
                }
            }
        }
        if rings != 0 {
            println!(
                "routed_input_rings={rings} routed_skipped_rings={skipped} routed_skip_pct={:.3}",
                100. * skipped as f64 / rings as f64
            );
        }
        true
    }
    pub fn lin(&mut self, x: Wire, c: i32) {
        if self.record() {
            self.linear.push((x.i, c));
        }
    }
    pub fn prod(&mut self, x: Wire, y: Wire, c: i32) {
        if self.record() {
            self.products.push((x.i, y.i, c));
        }
    }
    pub fn end(&mut self, c: i32) {
        if self.record() {
            self.gates.push(Gate {
                linear: self.linear.len() as u32,
                products: self.products.len() as u32,
                constant: c,
                kind: GateKind::Ordinary,
            });
        }
    }
    fn group_last_three(&mut self, first: GateKind) {
        if self.record() {
            let i = self.gates.len() - 3;
            self.gates[i].kind = first;
            self.gates[i + 1].kind = GateKind::Grouped;
            self.gates[i + 2].kind = GateKind::Grouped;
        }
    }
    pub fn equation(&mut self, t: &[(Wire, i32)], c: i32) {
        if self.record() {
            for &(x, s) in t {
                self.lin(x, s);
            }
            self.end(c);
        }
    }
    pub fn add(&mut self, x: Wire, y: Wire) -> Wire {
        let z = self.int(x.x + y.x, 16);
        self.equation(&[(x, 1), (y, 1), (z, -1)], 0);
        z
    }
    // Round to nearest (halves toward +infinity), then saturate. The two
    // overflow amounts are nonnegative and vanish away from their endpoint.
    pub fn rq(&mut self, x: Wire, s: u8) -> Wire {
        let q = (x.x + (1 << (s - 1))) >> s;
        let z = self.int(q.clamp(-128, 127), 8);
        if self.active() {
            let a = self.alloc((q - 127).max(0), 24 - s.min(16), 0);
            let b = self.alloc((-128 - q).max(0), 24 - s.min(16), 0);
            if self.mode == Mode::Prove {
                // All rq inputs are signed. Even a rounded endpoint has
                // magnitude <= 2^(input_bits-1-s), so both saturation
                // slacks fit in input_bits-s unsigned bits.
                let used = self.cells[x.i as usize].bits.saturating_sub(s.into());
                for slack in [a, b] {
                    let cell = self.cells[slack.i as usize];
                    if used < cell.bits {
                        self.zero_prefixes.push((
                            (cell.start + used) as usize,
                            (cell.bits - used) as usize,
                            self.tokens.len(),
                        ));
                    }
                }
            }
            let r = self.alloc((x.x + (1 << (s - 1))) & ((1 << s) - 1), s, 0);
            self.equation(
                &[(x, 1), (z, -(1 << s)), (a, -(1 << s)), (b, 1 << s), (r, -1)],
                1 << (s - 1),
            );
            self.prod(a, z, 1);
            self.equation(&[(a, -127)], 0);
            self.prod(b, z, 1);
            self.equation(&[(b, 128)], 0);
            self.group_last_three(GateKind::Round);
        }
        z
    }
    pub fn norm(&mut self, v: &[Wire]) -> Vec<Wire> {
        let n = v.len() as i32;
        let ss = n + v.iter().map(|a| a.x * a.x).sum::<i32>();
        // floor(1024 / sqrt(1 + mean(x^2))) from two integer brackets.
        let bound = n << 20;
        let iv = (bound / ss).isqrt();
        let inv = self.alloc(iv, 11, 0);
        if self.active() {
            let sum = self.alloc(ss, 31, 0);
            let square = self.alloc(iv * iv, 21, 0);
            for &a in v {
                self.prod(a, a, 1);
            }
            self.equation(&[(sum, -1)], n);
            self.prod(inv, inv, 1);
            self.equation(&[(square, -1)], 0);
            let lo = self.alloc(bound - iv * iv * ss, 30, 0);
            let hi = self.alloc(
                ((iv + 1) as i64 * (iv + 1) as i64 * ss as i64 - bound as i64 - 1) as i32,
                31,
                0,
            );
            self.prod(square, sum, 1);
            self.equation(&[(lo, 1)], -bound);
            self.prod(square, sum, 1);
            self.prod(inv, sum, 2);
            self.equation(&[(sum, 1), (hi, -1)], -bound - 1);
        }
        v.iter()
            .map(|&a| {
                let x = self.int(a.x * iv, 24);
                self.prod(a, inv, 1);
                self.equation(&[(x, -1)], 0);
                self.rq(x, 6)
            })
            .collect()
    }
    pub fn lut(&mut self, x: Wire, silu: bool, tab: &[i32; 256]) -> Wire {
        let i = (x.x + 128) as usize;
        let y = if silu {
            self.int(tab[i], 8)
        } else {
            self.alloc(tab[i], 13, 0)
        };
        if self.active() {
            if self.mode == Mode::Values {
                let offset = self.values.len();
                self.values.resize(offset + 32, 0);
                self.values[offset + i / 16] = 1;
                self.values[offset + 16 + i % 16] = 1;
                return y;
            }
            let row = self.cells.len() as u32;
            let mut selectors = [Wire::default(); 32];
            for (j, r) in selectors.iter_mut().enumerate() {
                *r = self.alloc((j == i / 16 || j == 16 + i % 16) as i32, 1, 0);
                self.lin(*r, 1);
                if j % 16 == 15 {
                    self.end(-1);
                }
            }
            for (j, r) in selectors.into_iter().enumerate() {
                self.lin(r, if j < 16 { j as i32 * 16 } else { j as i32 - 16 });
            }
            self.equation(&[(x, -1)], -128);
            if self.record() {
                self.group_last_three(GateKind::Grouped);
                self.lookups.push(Lookup {
                    gate: self.gates.len() - 3,
                    input: x.i,
                    row,
                    col: row + 16,
                    out: y.i,
                    silu,
                });
            }
        }
        y
    }
    pub fn softmax(&mut self, s: &[Wire], exp: &[i32; 256]) -> Vec<Wire> {
        let e: Vec<_> = s.iter().map(|&v| self.lut(v, false, exp)).collect();
        let live = if self.active() {
            self.time + 1
        } else {
            e.len()
        };
        let z = self.alloc(e[..live].iter().map(|x| x.x).sum(), 21, 0);
        for (j, &x) in e.iter().enumerate() {
            self.lin(
                Wire {
                    i: tagged(x.i, j),
                    ..x
                },
                1,
            )
        }
        self.equation(&[(z, -1)], 0);
        e.iter()
            .enumerate()
            .map(|(j, &x)| {
                let n = if j < live { 127 * x.x } else { 0 };
                let x = Wire {
                    i: tagged(x.i, j),
                    ..x
                };
                let p = self.alloc(n / z.x, 7, 0);
                if self.active() {
                    let r = self.alloc(n % z.x, 21, 0);
                    // Future keys have zero numerator. The complement
                    // slack and the biased score are not generally zero.
                    if self.mode == Mode::Prove && j >= 32 {
                        self.zero_prefixes.push((
                            self.cells[p.i as usize].start as usize,
                            7 + 21,
                            j,
                        ));
                    }
                    let c = self.alloc(z.x - 1 - r.x, 21, 0);
                    self.prod(p, z, 1);
                    self.equation(&[(r, 1), (x, -127)], 0);
                    self.equation(&[(r, 1), (c, 1), (z, -1)], 1);
                }
                p
            })
            .collect()
    }
    // A set of k distinct winners. Multiplying the margin by the bit
    // instead of the score and cutoff separately saves one product:
    // key - cut = b * (2 * margin + 1) - margin - 1.
    pub fn top_mask(&mut self, s: &[Wire], k: usize, score_bits: u8) -> (Vec<usize>, Vec<Wire>) {
        let n = s.len() as i32;
        let mut ids: Vec<_> = (0..s.len()).collect();
        ids.select_nth_unstable_by_key(k - 1, |&i| (-s[i].x, i));
        ids.truncate(k);
        if !self.active() {
            return (ids, vec![]);
        }
        // Dot products have magnitude <= 512 * 128 * 8. Even with
        // 1024 experts their key differences fit 31 unsigned bits.
        let bits = (score_bits + s.len().next_power_of_two().ilog2() as u8).min(31);
        let key = |i: usize| s[i].x * n - i as i32;
        let cut = self.int(key(ids[k - 1]), bits);
        let mask: Vec<_> = (0..s.len())
            .map(|i| self.alloc(i32::from(key(i) >= cut.x), 1, 0))
            .collect();
        for &b in &mask {
            self.lin(b, 1);
        }
        self.end(-(k as i32));
        for (i, &b) in mask.iter().enumerate() {
            let d = key(i) - cut.x;
            let m = self.alloc(if d >= 0 { d } else { -1 - d }, bits, 0);
            self.prod(b, m, 2);
            self.equation(&[(b, 1), (m, -1), (s[i], -n), (cut, 1)], i as i32 - 1);
        }
        (ids, mask)
    }

    fn indicator(&mut self, n: usize, index: usize) -> Vec<Wire> {
        let select: Vec<_> = (0..n)
            .map(|i| self.alloc(i32::from(i == index), 1, 0))
            .collect();
        for &b in &select {
            self.lin(b, 1);
        }
        self.end(-1);
        select
    }

    // Each slot runs the same FFN and their outputs are added, so any
    // permutation of the selected set gives the same integer result.
    pub fn top(&mut self, s: &[Wire], k: usize) -> Vec<Selection> {
        let (mut ids, mask) = self.top_mask(s, k, 22);
        ids.sort_unstable_by_key(|&i| (-s[i].x, i));
        if !self.active() {
            return ids
                .into_iter()
                .map(|id| Selection {
                    id,
                    row: vec![],
                    col: vec![],
                })
                .collect();
        }
        if self.record() {
            self.selections.push(mask[0].i);
        }
        if k == 1 {
            return vec![Selection {
                id: ids[0],
                row: mask,
                col: vec![],
            }];
        }
        if s.len() < 64 {
            // Small banks use fewer bits with flat, signed-byte inputs.
            let out: Vec<_> = ids
                .into_iter()
                .map(|id| Selection {
                    id,
                    row: self.indicator(s.len(), id),
                    col: vec![],
                })
                .collect();
            for (i, b) in mask.into_iter().enumerate() {
                for sel in &out {
                    self.lin(sel.row[i], 1);
                }
                self.equation(&[(b, -1)], 0);
            }
            return out;
        }

        let rows = s.len().div_ceil(BANK_COLS);
        let mut out = Vec::with_capacity(k);
        let mut packed = Vec::with_capacity(k);
        for id in ids {
            let row = self.indicator(rows, id / BANK_COLS);
            let col = self.indicator(BANK_COLS, id % BANK_COLS);
            let value = self.alloc(1 << (id % BANK_COLS), BANK_COLS as u8, 0);
            for (j, &b) in col.iter().enumerate() {
                self.lin(b, 1 << j);
            }
            self.equation(&[(value, -1)], 0);
            packed.push(value);
            out.push(Selection { id, row, col });
        }
        // Each slot adds a single power of two to exactly one row.
        // A carry strictly reduces total popcount, but the mask has k
        // ones. Thus the packed equality rules out duplicate and padded IDs.
        for (r, chunk) in mask.chunks(BANK_COLS).enumerate() {
            for (sel, &value) in out.iter().zip(&packed) {
                self.prod(sel.row[r], value, 1);
            }
            for (j, &b) in chunk.iter().enumerate() {
                self.lin(b, -(1 << j));
            }
            self.end(0);
        }
        out
    }
    pub fn winner(&mut self, s: &[Wire], claimed: Option<usize>, score_bits: u8) -> usize {
        let i =
            claimed.unwrap_or_else(|| (0..s.len()).max_by_key(|&j| (s[j].x, -(j as i32))).unwrap());
        if self.active() {
            if self.record() {
                self.slack = self.cells.len();
            }
            for (j, &x) in s.iter().enumerate() {
                if j == i {
                    continue;
                }
                // An earlier ID must lose strictly. The two-layer fixture
                // has signed 17-bit logits, the transformer has 22-bit logits.
                let delta = i32::from(j < i);
                let direct = self.tokens.is_empty();
                let d = self.alloc(s[i].x - x.x - delta, score_bits, 0);
                if direct {
                    self.equation(&[(s[i], 1), (x, -1), (d, -1)], -delta);
                }
            }
        }
        i
    }
}

#[test]
fn rounding_saturation_and_ties() {
    let mut c = Cone::new(Mode::Prove);
    for (x, y) in [
        (-100000, -128),
        (-514, -128),
        (-6, -1),
        (-2, 0),
        (2, 1),
        (506, 127),
        (100000, 127),
    ] {
        let w = c.int(x, 22);
        assert_eq!(c.rq(w, 2).x, y);
    }
    let tied: Vec<_> = [5, 5, 5, -20].into_iter().map(|v| c.int(v, 22)).collect();
    assert_eq!(c.winner(&tied, None, 22), 0);
    let routing = c.top(&tied, 2);
    assert_eq!((routing[0].id, routing[1].id), (0, 1));
}

// Re-derive both lookup tables with exact integer bounds on e^(n/16), so no
// entry depends on a floating-point library.
#[test]
fn lookup_tables_are_exact() {
    use num_bigint::BigInt;
    const TERMS: u32 = 120;
    // den * e^(n/16) lies in [sum - tail, sum + tail] for |n| <= 256: the
    // terms after TERMS are below a geometric series with ratio 16/121.
    let bounds = |n: i64| {
        assert!(n.abs() <= 256);
        let (n, sixteen) = (BigInt::from(n), BigInt::from(16));
        let mut den = BigInt::from(1);
        for k in 1..=TERMS {
            den *= &sixteen * k;
        }
        let (mut sum, mut scale) = (BigInt::from(0), den.clone());
        for k in 0..TERMS {
            sum += n.pow(k) * &scale;
            scale /= &sixteen * (k + 1);
        }
        assert_eq!(scale, BigInt::from(1));
        let tail = BigInt::from(n.pow(TERMS).magnitude().clone()) * 2;
        (&sum - &tail, sum + tail, den)
    };
    for i in 0..256 {
        let j = i as i64 - 128;
        // SiLU: 16 v / (1 + e^-v) = j / (1 + E) with E = e^(-j/16) = p / den.
        let (lo, hi, den) = bounds(-j);
        assert!(lo > BigInt::from(0));
        let s = BigInt::from(SILU_TABLE[i]);
        for p in [&lo, &hi] {
            let (num, d) = (2 * j * &den, &den + p);
            assert!(
                (2 * &s - 1) * &d < num && num < (2 * &s + 1) * &d,
                "silu {i}"
            );
        }
        // exp: 4096 e^((j - 127) / 16) = 4096 p / den.
        let (lo, hi, den) = bounds(j - 127);
        let e = BigInt::from(EXP_TABLE[i]);
        for p in [&lo, &hi] {
            let num: BigInt = 8192 * p;
            assert!(num < (2 * &e + 1) * &den, "exp {i}");
            assert!(e == BigInt::from(1) || (2 * &e - 1) * &den < num, "exp {i}");
        }
    }
    assert_eq!((EXP_TABLE[0], EXP_TABLE[255]), (1, 4096));
    assert_eq!(
        (SILU_TABLE[0], SILU_TABLE[128], SILU_TABLE[255]),
        (0, 0, 127)
    );
}

#[test]
fn cutoff_and_factored_bank_counts() {
    let mut c = Cone::new(Mode::Prove);
    let scores: Vec<_> = (0..256)
        .map(|i| c.int(if i == 255 { 1 } else { 0 }, 22))
        .collect();
    let before = c.bits;
    let selection = c.top(&scores, 8);
    assert_eq!(
        selection.iter().map(|s| s.id).collect::<Vec<_>>(),
        [255, 0, 1, 2, 3, 4, 5, 6]
    );
    assert_eq!(c.bits - before, 30 + 256 * 31 + 8 * 48);
    assert_eq!(c.gates.len(), 257 + 8 * 3 + 16);
    assert_eq!(c.products.len(), 256 + 16 * 8);
    assert_eq!(c.cells.iter().filter(|x| x.bits == 1).count(), 256 + 8 * 32);
}
