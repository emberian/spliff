//! One fixed layout for deposition, local folding, and the masked opening.
//! Every coordinate is binary. Signed words are little-endian two's complement.
use super::*;
use spliff_core::field::{add60, inner60, mul60, sub60, transform_ring60};
use spliff_verify::{
    pcs::{PcsKey, PCS_BLOCK, PCS_RANK},
    relation::{Equation, Form, System},
    terminal,
};

#[derive(Clone, Copy)]
pub(super) struct Word(usize, usize);
impl Word {
    fn shift(self, n: usize) -> Self {
        Self(self.0 + n, self.1)
    }
    fn slice(self, start: usize, bits: usize) -> Self {
        debug_assert!(start + bits <= self.1);
        Self(self.0 + start, bits)
    }
    fn sign(self) -> Self {
        self.slice(self.1 - 1, 1)
    }
    fn put(self, row: &mut [u64], v: i32) {
        crate::Row {
            data: row,
            pos: self.0,
        }
        .put(v as u64 & ((1 << self.1) - 1), self.1);
    }
    pub(super) fn signed(self, row: &[u64]) -> i64 {
        let (k, shift) = (self.0 / 64, self.0 % 64);
        let mut low = row[k] >> shift;
        if shift + self.1 > 64 {
            low |= row[k + 1] << (64 - shift);
        }
        let pad = 64 - self.1;
        ((low << pad) as i64) >> pad
    }
    fn add(self, f: &mut Form, scale: i64, signed: bool) {
        for j in 0..self.1 {
            let sign = if signed && j + 1 == self.1 { -1 } else { 1 };
            f.term(self.0 + j, (sign * scale) << j);
        }
    }
    fn form(self, signed: bool) -> Form {
        let mut f = Form::default();
        self.add(&mut f, 1, signed);
        f
    }
    fn add_e4(self, forms: &mut [Form; 4], scale: E4) {
        for (f, mut k) in forms.iter_mut().zip(scale.0) {
            for b in 0..self.1 {
                f.push_raw(self.0 + b, if b + 1 == self.1 { sub60(0, k) } else { k });
                k = add60(k, k);
            }
        }
    }
    pub(super) fn fold(self, z: &[[i32; TAU]]) -> [i64; TAU] {
        let mut acc = [0; TAU];
        for j in 0..self.1 {
            let sign = if j + 1 == self.1 { -1 } else { 1 };
            for (a, &v) in acc.iter_mut().zip(&z[self.0 + j]) {
                *a += sign * (i64::from(v) << j);
            }
        }
        acc
    }
}

struct Expert {
    b: Word,
    pivot: Word,
    margin: Word,
    selected: [Word; WIDTH],
    relu: Word,
    product: Word,
}
struct Layer {
    x: [Word; WIDTH],
    y: [Word; Y],
    cut: Word,
    experts: [Expert; EXPERTS],
    residual: [Word; WIDTH],
}

pub(super) struct Layout {
    bits: usize,
    layers: Vec<Layer>,
    pub words: usize,
    pub weight_words: usize,
    pub inputs: Vec<Word>,
    pub outputs: Vec<Word>,
}

impl Layout {
    pub fn new(vk: &ModelCommitment) -> Self {
        let bits = vk.bits;
        // Four signed weight/activation products fit in bits + 10. The
        // suffix uses two more bits and a difference needs one extra bit.
        let n = bits + 10;
        let mut next = 0;
        let mut word = |width| {
            let w = Word(next, width);
            next += width;
            w
        };
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut layers = Vec::new();
        for _ in 0..vk.layers {
            let layer = Layer {
                x: std::array::from_fn(|_| word(8)),
                y: std::array::from_fn(|_| word(n)),
                cut: word(n + 3),
                experts: std::array::from_fn(|_| Expert {
                    b: word(1),
                    pivot: word(1),
                    margin: word(n + 3),
                    selected: std::array::from_fn(|_| word(8)),
                    relu: word(7),
                    product: word(15),
                }),
                residual: std::array::from_fn(|_| word(9)),
            };
            inputs.extend(layer.x);
            for e in &layer.experts {
                inputs.extend(e.selected);
            }
            inputs.extend(layer.experts.iter().map(|e| e.product.slice(5, 8)));
            outputs.extend(layer.y);
            layers.push(layer);
        }
        Self {
            bits,
            layers,
            words: next.div_ceil(64),
            weight_words: vk.layers * WEIGHTS * bits / 64,
            inputs,
            outputs,
        }
    }

    pub fn pack(&self, step: &TokenTraceStep, row: &mut [u64]) {
        row.fill(0);
        for (l, a) in self.layers.iter().zip(&step.layers) {
            for (w, v) in l.x.iter().zip(a.x) {
                w.put(row, v.into());
            }
            for (w, v) in l.y.iter().zip(a.y) {
                w.put(row, v);
            }
            l.cut.put(row, a.cut);
            for (e, s) in l.experts.iter().enumerate() {
                s.margin.put(row, a.margins[e] as i32);
                if !a.winners.contains(&(e as u8)) {
                    continue;
                }
                s.b.put(row, 1);
                s.pivot.put(row, i32::from(a.margins[e] == 0));
                for (w, v) in s.selected.iter().zip(a.x) {
                    w.put(row, v.into());
                }
                let r = EXPERTS + 2 * e;
                let (relu, product) = gated(a.y[r], a.y[r + 1], self.bits);
                s.relu.put(row, relu);
                s.product.put(row, product);
            }
            for (j, w) in l.residual.iter().enumerate() {
                w.put(row, residual(a.x[j], a.y[3 * EXPERTS + j], self.bits));
            }
        }
    }

    pub fn offset(&self, i: usize) -> usize {
        (self.weight_words + i * self.words) * 64
    }

    /// Evaluate the squared norm of the cutoff residual on live lanes.
    /// Each term is a scalar times a bit plane. Its inner product with
    /// another plane is popcount(a & b). Use integers so there can be no
    /// cancellation between tokens, experts or layers in the positive cone.
    pub fn router_gram(&self, planes: &[[u64; EPOCH_SIZE / 64]], len: usize) -> bool {
        let mut terms = Zeroizing::new(Vec::<(i64, u64)>::with_capacity(96));
        for tile in 0..len.div_ceil(64) {
            let live = u64::MAX >> (64 - (len - tile * 64).min(64));
            for l in &self.layers {
                for (e, s) in l.experts.iter().enumerate() {
                    let negative = !planes[s.b.0][tile] & live;
                    // For b=0, complement the margin bits and extend the
                    // sign. This gives -m-1. For b=1 the value is m.
                    terms.push((e as i64, live));
                    terms.push((-(1 << s.margin.1), negative));
                    for j in 0..s.margin.1 {
                        terms.push((1 << j, (planes[s.margin.0 + j][tile] ^ negative) & live));
                    }
                    for (w, k) in [(l.cut, 1), (l.y[e], -(EXPERTS as i64))] {
                        for j in 0..w.1 {
                            let scale = if j + 1 == w.1 { -k } else { k };
                            terms.push((scale << j, planes[w.0 + j][tile] & live));
                        }
                    }
                    let mut norm = 0i128;
                    for (i, &(a, x)) in terms.iter().enumerate() {
                        let mut dot = a * i64::from(x.count_ones());
                        for &(b, y) in &terms[..i] {
                            dot += 2 * b * i64::from((x & y).count_ones());
                        }
                        norm += i128::from(a) * i128::from(dot);
                    }
                    if norm != 0 {
                        return false;
                    }
                    terms.zeroize();
                }
            }
        }
        true
    }

    /// Every state's public endpoint has three output bits. An unvisited
    /// state gets a tautology in the same position, preserving the pad count.
    pub fn base(&self, endpoints: &[Option<u8>; VOCAB]) -> System {
        let mut sys = System {
            coords: self.offset(VOCAB),
            ..Default::default()
        };
        for i in 0..sys.coords {
            sys.bit(i);
        }
        for (i, output) in endpoints.iter().enumerate() {
            let w = |word: Word| word.shift(self.offset(i));
            let emb = embedding(i as u8);
            for (p, l) in self.layers.iter().enumerate() {
                for j in 0..WIDTH {
                    let input = if p == 0 {
                        Form::constant(signed60(emb[j].into()))
                    } else {
                        w(self.layers[p - 1].residual[j].slice(1, 8)).form(true)
                    };
                    sys.equal(w(l.x[j]).form(true), input);
                    let mut f = w(l.residual[j]).form(true);
                    w(l.x[j]).add(&mut f, -1, true);
                    w(l.y[3 * EXPERTS + j].slice(self.bits - 1, 8)).add(&mut f, -1, true);
                    sys.zero(f);
                }
                let mut count = Form::constant(P60 - TOP_K as u64);
                let mut pivot = Form::constant(P60 - 1);
                for (e, s) in l.experts.iter().enumerate() {
                    let b = w(s.b);
                    b.add(&mut count, 1, false);
                    w(s.pivot).add(&mut pivot, 1, false);
                    // b(2m+1) = E*score-e-cut+m+1. All signed terms are
                    // <2^29, so equality in F60 is integer equality here.
                    let mut rhs = Form::constant(signed60(1 - e as i128));
                    w(l.y[e]).add(&mut rhs, EXPERTS as i64, true);
                    w(l.cut).add(&mut rhs, -1, true);
                    w(s.margin).add(&mut rhs, 1, false);
                    let mut twice = Form::one();
                    w(s.margin).add(&mut twice, 2, false);
                    sys.equations.push(Equation(b.form(false), twice, rhs));
                    let mut anchor = Form::one();
                    w(s.margin).add(&mut anchor, 1, false);
                    b.add(&mut anchor, -1, false);
                    sys.equations
                        .push(Equation(w(s.pivot).form(false), anchor, Form::default()));
                    for j in 0..WIDTH {
                        sys.equations.push(Equation(
                            b.form(false),
                            w(l.x[j]).form(true),
                            w(s.selected[j]).form(true),
                        ));
                    }
                    let gate = w(l.y[EXPERTS + 2 * e].slice(self.bits, 8));
                    let up = w(l.y[EXPERTS + 2 * e + 1].slice(self.bits, 8));
                    let mut positive = Form::one();
                    gate.sign().add(&mut positive, -1, false);
                    sys.equations
                        .push(Equation(positive, gate.form(true), w(s.relu).form(false)));
                    sys.equations.push(Equation(
                        w(s.relu).form(false),
                        up.form(true),
                        w(s.product).form(true),
                    ));
                }
                sys.zero(count);
                sys.zero(pivot);
            }
            for j in 0..3 {
                let bit = w(self.layers.last().unwrap().residual[j].sign());
                let expected = output.map_or_else(
                    || bit.form(false),
                    |v| Form::constant(u64::from(v >> j & 1)),
                );
                sys.equal(bit.form(false), expected);
            }
        }
        sys
    }

    pub fn rounds(&self) -> usize {
        // Four PM60 image checks, one E4 check per V entry, and the
        // random linear combination of the eighteen final identities.
        let n = self.base(&[None; VOCAB]).equations.len() + 4 + 4 * self.inputs.len() + 4;
        (n + 2).next_power_of_two().ilog2() as usize
    }

    pub fn bind(
        &self,
        sys: &mut System,
        vk: &ModelCommitment,
        tr: &mut Transcript,
        eq: &[E4],
        v: &[E4],
        batch: &Batch,
    ) {
        for value in v {
            tr.absorb_e4(value);
        }
        for _ in 0..4 {
            sys.zero(image_check(vk, self.weight_words, tr));
        }
        let mut forms = vec![
            [
                Form::default(),
                Form::default(),
                Form::default(),
                Form::default()
            ];
            v.len()
        ];
        for (row, &r) in eq.iter().enumerate() {
            let first = row / Y * X + x_start(row % Y);
            for j in 0..WIDTH {
                Word((row * WIDTH + j) * self.bits, self.bits).add_e4(&mut forms[first + j], r);
            }
        }
        for (f, z) in forms.into_iter().zip(v) {
            for (l, r) in f.into_iter().zip(z.0) {
                sys.equal(l, Form::constant(r));
            }
        }
        // Transpose the public selection matrices through the fold. In
        // particular, a repeated state has one coefficient for each visit.
        let beta: [E4; TAU] = std::array::from_fn(|_| tr.draw_e4(b"co/column"));
        let mut collapse = std::array::from_fn(|_| Form::default());
        for (i, row) in batch.iter().enumerate() {
            let scale = E4::sum_products(row.iter().copied().zip(beta));
            for (&word, &c) in self.inputs.iter().zip(v) {
                word.shift(self.offset(i))
                    .add_e4(&mut collapse, scale.mul(c));
            }
            for (&word, &c) in self.outputs.iter().zip(eq) {
                word.shift(self.offset(i))
                    .add_e4(&mut collapse, E4::ZERO.sub(scale.mul(c)));
            }
        }
        for f in collapse {
            sys.zero(f);
        }
    }
}

// Check <u, A w> = <u, root> after fixing all the bits of w. For a
// negacyclic matrix A, A^T u = (A u*)*. Use the existing PM60 slot key.
fn image_check(vk: &ModelCommitment, words: usize, tr: &mut Transcript) -> Form {
    let mut reader = blake3::Hasher::new_keyed(&tr.squeeze_digest(b"co/model")).finalize_xof();
    let mut u = [0; PCS_RANK * 64];
    let mut rhs = 0;
    let mut bytes = [0; 8 * PCS_RANK * 64];
    reader.fill(&mut bytes);
    for ((x, &y), b) in u
        .iter_mut()
        .zip(vk.root.as_flattened())
        .zip(bytes.as_chunks::<8>().0)
    {
        let mut a = *b;
        loop {
            *x = u64::from_le_bytes(a) & ((1 << 60) - 1);
            if *x < P60 {
                break;
            }
            reader.fill(&mut a);
        }
        rhs = add60(rhs, mul60(*x, y));
    }
    let adj = terminal::adjoint(&u);
    let key = PcsKey::universal();
    let mut f = Form::constant(sub60(0, rhs));
    for j in 0..words {
        let column: [Ring60; PCS_RANK] = std::array::from_fn(|i| key.inner[i * PCS_BLOCK + j]);
        let mut row = inner60(&column, &adj);
        transform_ring60(&mut row, true);
        f.push_raw(64 * j, row[0]);
        for k in 1..64 {
            f.push_raw(64 * j + k, sub60(0, row[64 - k]));
        }
    }
    f
}

// Exercise the relation independently of push_token's host-side checks.
#[test]
fn opening_constrains_private_words_and_public_outputs() -> Result<()> {
    let bank = Checkpoint::in_tree();
    let s = CoInferenceSession::new(&bank, TerminalProfile::CompactZk)?;
    let layout = &s.layout;
    let mut tr = Transcript::cascade();
    let (_, eq) = challenges(&mut tr, b"relation test", layout.outputs.len());
    let mut v = project_weights(bank.weights(), &eq);
    let batch = [[E4::ONE; TAU]; VOCAB];
    let mut ids = std::array::from_fn(|i| Some(s.traces[i].output_id));
    let build = |ids: &[Option<u8>; VOCAB], v: &[E4]| {
        let mut sys = layout.base(ids);
        layout.bind(&mut sys, &s.vk, &mut tr.clone(), &eq, v, &batch);
        sys
    };
    let valid = |sys: &System, x: &[i64]| {
        sys.equations
            .iter()
            .all(|Equation(a, b, c)| mul60(a.eval(x), b.eval(x)) == c.eval(x))
    };
    let mut x: Vec<i64> = s
        .basis
        .iter()
        .flat_map(|w| (0..64).map(move |b| ((w >> b) & 1) as i64))
        .collect();
    let sys = build(&ids, &v);
    assert!(valid(&sys, &x));
    let layer = &layout.layers[0];
    let e = &layer.experts[0];
    // The low gate bit is discarded by quantization. Only the bilinear
    // identity catches this change to the claimed projection.
    for word in [
        layer.x[0],
        layer.y[EXPERTS],
        layer.cut,
        e.b,
        e.margin,
        e.selected[0],
    ] {
        let i = layout.offset(0) + word.0;
        x[i] ^= 1;
        assert!(!valid(&sys, &x), "unconstrained wire {i}");
        x[i] ^= 1;
    }
    x[0] ^= 1;
    assert!(!valid(&sys, &x));
    x[0] ^= 1;
    ids[1] = ids[1].map(|v| v ^ 1);
    assert!(!valid(&build(&ids, &v), &x));
    ids[1] = None;
    v[0] = v[0].add(E4::ONE);
    assert!(!valid(&build(&ids, &v), &x));
    Ok(())
}

#[test]
fn gram_checks_live_margin_bits_only() -> Result<()> {
    let bank = Checkpoint::in_tree();
    let mut s = CoInferenceSession::new(&bank, TerminalProfile::CompactZk)?;
    for i in 0..128 {
        s.push_token(bank.step((i % VOCAB) as u8)?)?;
    }
    let word = s.layout.layers[1].experts[2].margin;
    let mut planes = s.planes.clone();
    assert!(s.layout.router_gram(&planes, 128));
    planes[word.0][1] ^= 1 << 7;
    assert!(s.layout.router_gram(&planes, 71));
    assert!(!s.layout.router_gram(&planes, 72));
    Ok(())
}
