//! A one-block, byte-level W4A8 language model trained on the license text.
//! Each position occupies ten consecutive Hotwire cycles. The bank is
//! head-major, newest token first. A mix rotates heads and a completed
//! token rotates lags. The cycle pointer checks both the phase and time.
//!
//! The checked output is the final greedy next byte. Public prompts are
//! byte ties. Private prompts and optional rank-one query adapters use
//! randomized PM60 images, independent of the public model identity.

use super::*;
use spliff_core::ShoutRomSpec;
mod image;
mod layers;
mod ports;
use image::{Opening, IMAGE};
use layers::{dense, embed, finish, matrix, mix, norm, scores};
use ports::{Circuit, Hot, ProductRom, Word};

const D: usize = 64;
const HEAD: usize = 16;
const HEADS: usize = D / HEAD;
const E: usize = 16;
const PHASES: usize = 2 * HEADS + 2;
const BLIND_BYTES: usize = 128;

const POS: usize = 256 * D;
const Q: usize = POS + D * D;
const K: usize = Q + D * D;
const V: usize = K + D * D;
const O: usize = V + D * D;
const ROUTER: usize = O + D * D;
const EXPERT: usize = ROUTER + E * D;
const LM: usize = EXPERT + E * 3 * D * D;
const MODEL_BYTES: &[u8; LM + 256 * D] = include_bytes!("../../fixtures/transformer-w4a8.bin");
const EXAMPLE: &[u8; 64] = b"Everyone is permitted to copy and distribute verbatim copies of ";
const TABLES: [&str; 4] = [
    "embed_rms_qkv",
    "causal_qk_softmax",
    "probability_value",
    "output_rms_top2_swiglu_lm",
];

/// Run the public training-text example. No external files or pretrained
/// third-party model are required.
pub fn committed_transformer(tokens: usize) -> Result<Witness> {
    let prompt = EXAMPLE.get(..tokens).ok_or("expected 16..=64 bytes")?;
    build(MODEL_BYTES, prompt, false, None).map(|a| a.witness)
}

/// Private raw bytes. An optional adapter is [A (64), B (64)] in signed
/// INT4, one sign-extended byte per coefficient. The opening randomness
/// is freshly sampled and never written to the relation or statement.
pub fn private_prompt(prompt: &[u8], adapter: Option<&[i8]>) -> Result<Witness> {
    build(MODEL_BYTES, prompt, true, adapter).map(|a| a.witness)
}

struct Artifact {
    witness: Witness,
    #[cfg(test)]
    marks: Vec<std::collections::HashMap<&'static str, u32>>,
}

#[derive(Default)]
struct Region {
    roms: Vec<ShoutRomSpec>,
    diagonal: Vec<([OneHotChunkSpec; 2], Word)>,
    spec: Option<TableSpec>,
    rows: Vec<Vec<u64>>,
    public: Vec<u8>,
    start: Vec<u32>,
    end: Vec<u32>,
    pointer: Vec<OneHotChunkSpec>,
    #[cfg(test)]
    marks: std::collections::HashMap<&'static str, u32>,
}

impl Region {
    fn push(&mut self, mut c: Circuit) {
        if let Some(mut spec) = c.spec.take() {
            spec.num_wires = c.pos;
            spec.num_hints = c.pos - c.first;
            spec.forward_schedule = (0..spec.num_hints)
                .map(|hint_idx| BitSliceOp::Hint {
                    dst: c.first + hint_idx,
                    hint_idx,
                })
                .collect();
            self.roms = c.roms;
            self.diagonal = c.diagonal;
            self.spec = Some(spec);
            self.start = c.start;
            self.end = c.end;
            self.pointer = c.pointer;
            #[cfg(test)]
            {
                self.marks = c.marks;
            }
        }
        assert_eq!(self.spec.as_ref().unwrap().num_wires, c.pos);
        self.rows.push(c.hints);
        self.public.extend(c.public);
    }

    fn install(self, w: &mut Witness, link: &mut HotwireLinkSpec) {
        let spec = self.spec.unwrap();
        let width = spec.num_hints as usize;
        let rows = self.rows;
        let public = (!self.public.is_empty()).then_some(self.public);
        let id = w.output_table(spec, rows.len(), public, 1, move |i, r| {
            r.data.copy_from_slice(&rows[i]);
            r.pos = width;
        });
        for mut rom in self.roms {
            rom.reader_table = id;
            rom.virtual_out_id = u16::try_from(w.srel.shout_roms.len()).unwrap();
            w.srel.shout_roms.push(rom);
        }
        for (chunks, out) in self.diagonal {
            let idx = w.srel.shout_roms.len() as u16;
            w.srel.shout_roms.push(spliff_core::ShoutRomSpec {
                name: format!("signed_byte_product_{idx}"),
                log_entries: 16,
                value_cols: vec![ProductRom::signed().encoded()],
                reader_table: id,
                addr_chunks: chunks.to_vec(),
                virtual_out_id: idx,
            });
            link.bindings
                .push(spliff_core::srel::WireLink::Rom(idx, 0, out.base, 16));
        }
        link.regions.push((id, self.pointer, self.start, self.end));
    }
}

fn clock(c: &mut Circuit, n: usize, t: usize, phase: usize) -> Hot {
    let time = c.hot(t, 64);
    c.eq(|p| time.read(p, |i| (i >= n) as i64));
    let tick = t * PHASES + phase;
    let bits = (n * PHASES).next_power_of_two().ilog2();
    let mut chunks = vec![];
    for b in (0..bits).step_by(4) {
        let len = 1 << (bits - b).min(4);
        let e = c.hot((tick >> b) & (len - 1), len);
        c.pointer.push(e.chunk());
        chunks.push((b, e));
    }
    let head = (1..PHASES - 1)
        .contains(&phase)
        .then(|| c.hot((phase - 1) / 2, HEADS));
    c.eq(|p| {
        for (b, e) in chunks {
            e.read(p, |i| (i as i64) << b);
        }
        time.read(p, |i| -((i * PHASES) as i64));
        if let Some(h) = head {
            h.read(p, |i| -(2 * i as i64));
            p.add(1, if phase % 2 == 1 { -1 } else { -2 });
        } else {
            p.add(1, -(phase as i64));
        }
    });
    time
}

struct Inputs<'a> {
    model: &'a [u8],
    prompt: &'a [u8],
    private: Option<Opening>,
    adapter: Option<(&'a [i8], Opening)>,
}

impl Inputs<'_> {
    fn project(&self, c: &mut Circuit, time: Hot, state: &mut State) {
        let token = self.prompt[time.index];
        let id = if let Some(ref opening) = self.private {
            let id = c.uint(i64::from(token), 8);
            opening.tie(c, &state.prompt, 4);
            for (i, &x) in state.prompt.iter().enumerate() {
                c.conditional(time.bit(i), x.n - id.n, 255, |p| {
                    x.add(p, 1);
                    id.add(p, -1);
                });
                if i >= self.prompt.len() {
                    c.eq(|p| x.add(p, 1));
                }
            }
            id
        } else {
            c.public[1] = token;
            Word::unsigned(10, 8, i64::from(token))
        };
        let x = embed(c, self.model, id, time);
        let pre = norm(c, &x);
        let delta = self.adapter.as_ref().map(|(_, opening)| {
            opening.tie(c, &state.adapter, 4 + IMAGE);
            image::lora(c, &pre, &state.adapter)
        });
        let q = dense(c, matrix(self.model, Q, D), &pre, delta.as_deref());
        let k = dense(c, matrix(self.model, K, D), &pre, None);
        let v = dense(c, matrix(self.model, V, D), &pre, None);
        c.mark("query", q[0].base);
        // The initial cache and every unused lag must be empty. Position
        // zero of each bank is reserved for this token's projections.
        let n = self.prompt.len();
        for lag in 0..n {
            let mut cells = vec![];
            for bank in [&state.k, &state.v] {
                for head in bank.chunks_exact(n * HEAD) {
                    cells.extend_from_slice(&head[lag * HEAD..(lag + 1) * HEAD]);
                }
            }
            let cap = 255 * cells.len() as i64;
            let used = lag > 0 && lag <= time.index;
            let slack = c.uint(
                if used { cap } else { 0 } - cells.iter().map(|x| x.raw().n).sum::<i64>(),
                15,
            );
            c.eq(|p| {
                slack.add(p, 1);
                for cell in cells {
                    cell.raw().add(p, 1);
                }
                time.read(p, |i| if lag > 0 && i >= lag { -cap } else { 0 });
            });
        }
        for h in 0..HEADS {
            let start = h * n * HEAD;
            state.k[start..start + HEAD].copy_from_slice(&k[h * HEAD..(h + 1) * HEAD]);
            state.v[start..start + HEAD].copy_from_slice(&v[h * HEAD..(h + 1) * HEAD]);
        }
        state.x = x;
        state.q = q;
    }
}

// Hotwire shares actual wires, including every intermediate head and the
// private opening's message. Each rotation is a fixed wire permutation.
struct State {
    k: Vec<Word>,
    v: Vec<Word>,
    x: Vec<Word>,
    q: Vec<Word>,
    heads: Vec<Word>,
    prob: Vec<Word>,
    prompt: Vec<Word>,
    adapter: Vec<Word>,
}

// A zero wire repeated eight times is offset-binary -128. Never use a
// dummy word for an arithmetic input.
const EMPTY: Word = Word {
    base: 0,
    bits: 8,
    bias: 128,
    n: -128,
};
const ZERO: Word = Word {
    base: 0,
    bits: 8,
    bias: 0,
    n: 0,
};

impl State {
    fn new(input: &Inputs<'_>) -> Self {
        let n = input.prompt.len();
        Self {
            k: vec![EMPTY; n * D],
            v: vec![EMPTY; n * D],
            x: vec![EMPTY; D],
            q: vec![EMPTY; D],
            heads: vec![EMPTY; D],
            prob: vec![ZERO; n],
            prompt: if input.private.is_some() {
                (0..D)
                    .map(|i| Word::unsigned(0, 8, input.prompt.get(i).copied().unwrap_or(0).into()))
                    .collect()
            } else {
                vec![]
            },
            adapter: input.adapter.as_ref().map_or(vec![], |(ab, _)| {
                ab.iter()
                    .map(|&n| Word {
                        base: 0,
                        bits: 4,
                        bias: 8,
                        n: n.into(),
                    })
                    .collect()
            }),
        }
    }

    fn visit(&mut self, mut f: impl FnMut(&mut Word)) {
        for v in [
            &mut self.k,
            &mut self.v,
            &mut self.x,
            &mut self.q,
            &mut self.heads,
            &mut self.prob,
            &mut self.prompt,
            &mut self.adapter,
        ] {
            for word in v {
                f(word);
            }
        }
    }
    fn load(&mut self, c: &mut Circuit) {
        let start = c.pos;
        self.visit(|x| {
            let raw = c.uint(x.raw().n, x.bits);
            x.base = raw.base;
            c.start.extend(raw.wires());
        });
        // A local matrix checker cannot see the adjoining Hotwire row.
        // Count set bits in each incoming block so even a single change
        // to a pass-through cache byte is locally observable. Full state
        // equality, including coordinated changes, uses the links.
        let end = c.pos;
        for base in (start..end).step_by(32768) {
            let range = base..(base + 32768).min(end);
            let count = range
                .clone()
                .map(|wire| {
                    let i = (wire - c.first) as usize;
                    ((c.hints[i / 64] >> (i % 64)) & 1) as i64
                })
                .sum();
            let expected = c.uint(count, 16);
            c.eq(|p| {
                for wire in range {
                    p.add(wire, 1);
                }
                expected.add(p, -1);
            });
        }
    }
    fn store(&mut self, c: &mut Circuit) {
        self.visit(|x| {
            if x.base == 0 {
                c.end.extend(std::iter::repeat_n(0, x.bits as usize));
            } else {
                c.end.extend(x.wires());
            }
        });
    }
    fn rotate_head(&mut self, c: &mut Circuit, n: usize) {
        let head = mix(c, &self.prob, &self.v[..n * HEAD], HEAD);
        self.heads.rotate_left(HEAD);
        self.heads[D - HEAD..].copy_from_slice(&head);
        self.k.rotate_left(n * HEAD);
        self.v.rotate_left(n * HEAD);
        self.q.rotate_left(HEAD);
        self.prob.fill(ZERO);
    }
    fn advance(&mut self, n: usize) {
        for bank in [&mut self.k, &mut self.v] {
            for h in bank.chunks_exact_mut(n * HEAD) {
                h.rotate_right(HEAD);
                h[..HEAD].fill(EMPTY);
            }
        }
        self.x.fill(EMPTY);
        self.q.fill(EMPTY);
        self.heads.fill(EMPTY);
    }
}

fn build(model: &[u8], prompt: &[u8], private: bool, adapter: Option<&[i8]>) -> Result<Artifact> {
    let n = prompt.len();
    if !(16..=64).contains(&n) {
        return Err("expected a 16..=64 byte prompt".into());
    }
    if model.len() != MODEL_BYTES.len()
        || model[Q..].iter().any(|&w| !(-8..=7).contains(&(w as i8)))
    {
        return Err("invalid W4 model".into());
    }
    if adapter
        .is_some_and(|a| !private || a.len() != 2 * D || a.iter().any(|x| !(-8..=7).contains(x)))
    {
        return Err("expected two signed INT4 adapter vectors of length 64".into());
    }
    let input = Inputs {
        model,
        prompt,
        private: private
            .then(|| Opening::new("spliff/transformer/prompt/v1", 1))
            .transpose()?,
        adapter: match adapter {
            Some(a) => Some((a, Opening::new("spliff/transformer/adapter/v1", 2)?)),
            None => None,
        },
    };
    let mut state = State::new(&input);
    let mut regions: [Region; 4] = Default::default();
    let digest = blake3::hash(model);
    let size = 4 + (usize::from(private) + usize::from(adapter.is_some())) * IMAGE + 32;
    // Fresh private padding on each shared boundary blinds the linear
    // combination of state bits in the Hotwire transcript.
    let mut coins = vec![0u8; BLIND_BYTES * (PHASES * n + 1)];
    getrandom::fill(&mut coins).map_err(|_| "state blinding randomness")?;
    for t in 0..n {
        for phase in 0..PHASES {
            let table = match phase {
                0 => 0,
                p if p == PHASES - 1 => 3,
                p if p % 2 == 1 => 1,
                _ => 2,
            };
            let region = &mut regions[table];
            let mut c = Circuit::new(TABLES[table], region.spec.is_none(), [size, 0, 0, 4][table]);
            c.native = !private;
            let time = clock(&mut c, n, t, phase);
            if !c.public.is_empty() {
                c.public[0] = t as u8;
                c.eq(|p| {
                    time.read(p, |i| i as i64);
                    p.word(2, 8, -1);
                });
                let pad = if table == 0 && private { 10 } else { 18 };
                c.eq(|p| p.word(pad, 34 - pad, 1));
            }
            state.load(&mut c);
            match table {
                0 => {
                    // Local rows also pin the complete model fingerprint, including
                    // experts not visited by this prompt. All weights additionally
                    // occur directly in the projections, ROMs or embedding ports.
                    c.public[size - 32..].copy_from_slice(digest.as_bytes());
                    for (i, &byte) in digest.as_bytes().iter().enumerate() {
                        c.eq(|p| {
                            p.word(2 + 8 * (size - 32 + i) as u32, 8, 1);
                            p.add(1, -i64::from(byte));
                        });
                    }
                    // At the first cycle these state lanes have no predecessor.
                    c.eq(|p| {
                        for x in state
                            .x
                            .iter()
                            .chain(&state.q)
                            .chain(&state.heads)
                            .chain(&state.prob)
                        {
                            x.raw().add(p, 1);
                        }
                    });
                    input.project(&mut c, time, &mut state);
                }
                1 => state.prob = scores(&mut c, &state.q[..HEAD], &state.k[..n * HEAD], time),
                2 => state.rotate_head(&mut c, n),
                _ => {
                    let pred = finish(&mut c, model, &state.x, &state.heads);
                    let last = time.bit(n - 1);
                    let next = if t + 1 == n { pred.index as u8 } else { 0 };
                    c.public[1] = next;
                    let out = Word::unsigned(10, 8, next.into());
                    c.conditional(last, pred.index as i64 - out.n, 255, |p| {
                        pred.read(p, |i| i as i64);
                        out.add(p, -1);
                    });
                    let slack = c.uint(255 * last.n - out.n, 8);
                    c.eq(|p| {
                        slack.add(p, 1);
                        out.add(p, 1);
                        last.add(p, -255);
                    });
                    state.advance(n);
                }
            }
            state.store(&mut c);
            let offset = BLIND_BYTES * (t * PHASES + phase);
            for &byte in &coins[offset..offset + BLIND_BYTES] {
                let z = c.uint(byte.into(), 8);
                c.start.extend(z.wires());
            }
            for &byte in &coins[offset + BLIND_BYTES..offset + 2 * BLIND_BYTES] {
                let z = c.uint(byte.into(), 8);
                c.end.extend(z.wires());
            }
            region.push(c);
        }
    }
    let mut witness = Witness::new(
        "committed-transformer",
        &[n as u8, private as u8, adapter.is_some() as u8],
    );
    let mut link = HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![],
    };
    #[cfg(test)]
    let marks = regions.iter().map(|r| r.marks.clone()).collect();
    for region in regions {
        region.install(&mut witness, &mut link);
    }
    witness.srel.hotwire = Some(link);
    Ok(Artifact {
        witness,
        #[cfg(test)]
        marks,
    })
}

#[cfg(test)]
mod tests;
