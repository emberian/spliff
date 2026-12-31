//! Single causal graph shared by the Q20 evaluator, floating audit and circuit.
use super::*;
use fixed::Lut;

pub(super) trait Graph<T: Copy> {
    fn stage(&self, _name: &'static str) {}
    fn causal(&self, _rows: Causal<'_, T>) -> Result<Option<Vec<T>>> {
        Ok(None)
    }
    fn argmax(&self, logits: &[T]) -> Result<u32> {
        Ok(self.top(logits, 1)[0] as u32)
    }
    fn config(&self) -> &PleConfig;
    fn constant(&self, q20: i32) -> T;
    fn add(&self, a: T, b: T) -> T;
    fn sub(&self, a: T, b: T) -> T;
    fn mul(&self, a: T, b: T) -> T;
    /// Keep the two rounding boundaries and the order of the expert sums.
    fn accumulate_expert(&self, output: &mut [T], weight: T, down: &[T]) {
        for (z, &d) in output.iter_mut().zip(down) {
            *z = self.add(*z, self.mul(weight, d));
        }
    }
    fn div_int(&self, a: T, n: i32) -> T;
    fn dot(&self, a: &[T], b: &[T]) -> T;
    fn lut(&self, kind: Lut, x: T) -> T;
    fn signed_sqrt(&self, x: T) -> T;
    fn relu(&self, x: T) -> T;
    /// One group. L2 uses sum of squares, otherwise mean of squares.
    fn norm(&self, x: &[T], l2: bool) -> Vec<T>;
    fn softmax(&self, x: &[T]) -> Vec<T>;
    fn top(&self, x: &[T], k: usize) -> Vec<usize>;
    /// Returns (cos, sin) for 32 split-half pairs.
    fn rope(&self, position: usize) -> [(T, T); 32];
    /// Raw tensor rows in activation precision, including vectors as a single row.
    fn read(&self, name: &str, first_row: usize, rows: usize) -> Result<Vec<T>>;
    fn linear(&self, name: &str, first_row: usize, rows: usize, x: &[T]) -> Result<Vec<T>>;
    fn take_linear(&self) -> Vec<LinearTrace> {
        Vec::new()
    }
}

pub(super) struct LayerState<T> {
    conv: Vec<Vec<T>>,
    ple: Vec<Vec<T>>,
    keys: Vec<Vec<T>>,
    values: Vec<Vec<T>>,
    decays: Vec<Vec<T>>,
    index: Vec<Vec<T>>,
    blocks: Vec<Vec<T>>,
}

impl<T> Default for LayerState<T> {
    fn default() -> Self {
        Self {
            conv: vec![],
            ple: vec![],
            keys: vec![],
            values: vec![],
            decays: vec![],
            index: vec![],
            blocks: vec![],
        }
    }
}

const WIDE: usize = HIDDEN * STREAMS;

fn norm<T: Copy>(g: &impl Graph<T>, x: &[T], gamma: &[T], width: usize) -> Vec<T> {
    x.chunks_exact(width)
        .flat_map(|row| g.norm(row, false))
        .zip(gamma.iter().cycle())
        .map(|(z, &w)| g.mul(z, w))
        .collect()
}

fn conv<T: Copy>(
    g: &impl Graph<T>,
    history: &mut Vec<Vec<T>>,
    x: &[T],
    weights: &[T],
    dilation: usize,
) -> Vec<T> {
    history.push(x.to_vec());
    let zero = g.constant(0);
    let out = weights
        .chunks_exact(4)
        .enumerate()
        .map(|(i, w)| {
            let taps: [T; 4] = std::array::from_fn(|j| {
                history
                    .len()
                    .checked_sub(1 + (3 - j) * dilation)
                    .map_or(zero, |k| history[k][i])
            });
            g.lut(Lut::Silu, g.dot(&taps, w))
        })
        .collect();
    if history.len() > 3 * dilation {
        history.remove(0);
    }
    out
}

fn ple<T: Copy>(
    g: &impl Graph<T>,
    history: &mut Vec<Vec<T>>,
    tokens: &[u32],
    res: &[T],
) -> Result<PleTrace<T>> {
    let rows = g.config().rows(tokens).to_vec();
    let mut embedding = Vec::with_capacity(HIDDEN);
    for &row in &rows {
        embedding.extend(g.read("per_layer_token_embd.weight", row, 1)?);
    }
    let key = g.linear("blk.1.ple_key.weight", 0, WIDE, &embedding)?;
    let value = g.linear("blk.1.ple_value.weight", 0, HIDDEN, &embedding)?;
    let normalized = |role: &str, x: &[T]| -> Result<_> {
        Ok(norm(
            g,
            x,
            &g.read(&format!("blk.1.ple_norm_{role}.weight"), 0, 1)?,
            HIDDEN,
        ))
    };
    let k = normalized("key", &key)?;
    let q = normalized("query", res)?;
    let gates: Vec<_> = k
        .chunks_exact(HIDDEN)
        .zip(q.chunks_exact(HIDDEN))
        .map(|(a, b)| {
            let score = g.mul(g.dot(a, b), g.constant(23170));
            g.lut(Lut::Sigmoid, g.signed_sqrt(score))
        })
        .collect();
    let gated: Vec<_> = gates
        .iter()
        .flat_map(|&gate| value.iter().map(move |&v| g.mul(gate, v)))
        .collect();
    let normed = normalized("conv", &gated)?;
    let taps = g.read("blk.1.ple_conv1d.weight", 0, WIDE)?;
    let c = conv(g, history, &normed, &taps, 3);
    let output = (0..WIDE)
        .map(|i| g.add(g.add(res[i], gated[i]), c[i]))
        .collect();
    Ok(PleTrace {
        rows,
        embedding,
        gates,
        output,
    })
}

// GGUF stores the effective 1+w gamma. The native loader subtracts one
// before using GemmaRmsNorm, whose constructor adds it back.
fn hc<T: Copy>(g: &impl Graph<T>, prefix: &str, res: &[T], inject: bool) -> Result<HcTrace<T>> {
    let norm = norm(
        g,
        res,
        &g.read(&format!("{prefix}_norm.weight"), 0, 1)?,
        HIDDEN,
    );
    let suffix = if inject { "_inject" } else { "" };
    let mut down = g.linear(
        &format!("{prefix}_down{suffix}.weight"),
        0,
        if inject { 260 } else { 256 },
        &norm,
    )?;
    let inject = down.split_off(256);
    for x in &mut down {
        *x = g.lut(Lut::Silu, g.div_int(*x, 4));
    }
    let up = g.linear(&format!("{prefix}_up.weight"), 0, WIDE, &down)?;
    let mixed = (0..HIDDEN)
        .map(|j| {
            let sum = (0..STREAMS).fold(g.constant(0), |s, h| {
                let i = h * HIDDEN + j;
                g.add(s, g.mul(norm[i], g.lut(Lut::Sigmoid, up[i])))
            });
            g.div_int(sum, 4)
        })
        .collect();
    Ok(HcTrace {
        norm,
        mixed,
        inject,
        output: vec![],
    })
}

fn combine<T: Copy>(g: &impl Graph<T>, res: &[T], out: &[T], inject: &[T]) -> Vec<T> {
    g.stage("hc");
    let mut r = Vec::with_capacity(WIDE);
    for (&a, row) in inject.iter().zip(res.chunks_exact(HIDDEN)) {
        let y = g.lut(Lut::Sigmoid, g.div_int(a, 4));
        let w = g.add(y, y);
        r.extend(row.iter().zip(out).map(|(&r, &v)| g.add(r, g.mul(w, v))));
    }
    r
}

fn moe<T: Copy>(g: &impl Graph<T>, layer: usize, x: &[T]) -> Result<MoeTrace<T>> {
    let router = g.linear(&format!("blk.{layer}.ffn_gate_inp.weight"), 0, 256, x)?;
    let experts = g.top(&router, 8);
    let probabilities = g.softmax(&experts.iter().map(|&i| router[i]).collect::<Vec<_>>());
    let shared_gate = g.lut(
        Lut::Sigmoid,
        g.linear(&format!("blk.{layer}.ffn_gate_inp_shexp.weight"), 0, 1, x)?[0],
    );
    let mut output = vec![g.constant(0); HIDDEN];
    for (&id, &p) in experts
        .iter()
        .zip(&probabilities)
        .chain([(&256, &shared_gate)])
    {
        let (suffix, index) = if id == 256 {
            ("shexp", 0)
        } else {
            ("exps", id)
        };
        let project = |name: &str, rows: usize, v: &[T]| {
            g.linear(
                &format!("blk.{layer}.ffn_{name}_{suffix}.weight"),
                index * rows,
                rows,
                v,
            )
        };
        let gate = project("gate", 512, x)?;
        let mut up = project("up", 512, x)?;
        for (u, a) in up.iter_mut().zip(gate) {
            *u = g.mul(g.lut(Lut::Silu, a), *u);
        }
        let down = project("down", HIDDEN, &up)?;
        g.accumulate_expert(&mut output, p, &down);
    }
    Ok(MoeTrace {
        router,
        experts,
        probabilities,
        shared_gate,
        output,
    })
}

fn head_slice<T>(x: &[T], head: usize, d: usize) -> &[T] {
    &x[head * d..(head + 1) * d]
}

/// A row of the recurrent state is a sum of decayed rank-one updates.
/// Store (k_i, delta_i, product of subsequent decays) and contract in
/// this order. Rounding a materialized state per element would differ.
fn recall<T: Copy>(g: &impl Graph<T>, s: &LayerState<T>, h: usize, key: &[T]) -> Vec<T> {
    let coeff: Vec<_> = s
        .keys
        .iter()
        .zip(&s.decays)
        .map(|(k, d)| g.mul(g.dot(key, head_slice(k, h % 16, 128)), d[h]))
        .collect();
    let mut column = Vec::with_capacity(coeff.len());
    (0..128)
        .map(|i| {
            column.clear();
            column.extend(s.values.iter().map(|v| v[h * 128 + i]));
            g.dot(&coeff, &column)
        })
        .collect()
}

fn gdn<T: Copy>(
    g: &impl Graph<T>,
    s: &mut LayerState<T>,
    l: usize,
    x: &[T],
) -> Result<GdnTrace<T>> {
    let packed = g.linear(&format!("blk.{l}.attn_qkv_gate.weight"), 0, 12288, x)?;
    let ba = g.linear(&format!("blk.{l}.ssm_beta_alpha.weight"), 0, 64, x)?;
    let taps = g.read(&format!("blk.{l}.ssm_conv1d.weight"), 0, WIDE)?;
    let conv = conv(g, &mut s.conv, &packed[..WIDE], &taps, 1);
    let a = g.read(&format!("blk.{l}.ssm_a"), 0, 1)?;
    let dt = g.read(&format!("blk.{l}.ssm_dt.bias"), 0, 1)?;
    let beta: Vec<_> = ba[..32].iter().map(|&b| g.lut(Lut::Sigmoid, b)).collect();
    // Stored ssm_a is already -exp(A_log).
    let decay: Vec<_> = (0..32)
        .map(|h| {
            let rate = g.lut(Lut::Softplus, g.add(ba[32 + h], dt[h]));
            g.lut(Lut::Exp, g.mul(a[h], rate))
        })
        .collect();
    let q: Vec<_> = conv[..2048]
        .chunks_exact(128)
        .flat_map(|t| g.norm(t, true))
        .map(|v| g.mul(v, g.constant(92682)))
        .collect();
    let k: Vec<_> = conv[2048..4096]
        .chunks_exact(128)
        .flat_map(|t| g.norm(t, true))
        .collect();
    let v = conv[4096..].to_vec();
    for factors in &mut s.decays {
        for (d, &z) in factors.iter_mut().zip(&decay) {
            *d = g.mul(*d, z);
        }
    }
    let previous = g.causal(Causal {
        query: &k,
        keys: &s.keys,
        values: &s.values,
        mixing: Mixing::Delta(&s.decays),
    })?;
    let mut delta = Vec::with_capacity(4096);
    for (h, &b) in beta.iter().enumerate() {
        let host;
        let memory = if let Some(all) = &previous {
            head_slice(all, h, 128)
        } else {
            host = recall(g, s, h, head_slice(&k, h % 16, 128));
            &host
        };
        delta.extend(
            head_slice(&v, h, 128)
                .iter()
                .zip(memory)
                .map(|(&z, &m)| g.mul(b, g.sub(z, m))),
        );
    }
    s.decays.push(vec![g.constant(SCALE); 32]);
    s.keys.push(k.clone());
    s.values.push(delta);
    let context = g
        .causal(Causal {
            query: &q,
            keys: &s.keys,
            values: &s.values,
            mixing: Mixing::Delta(&s.decays),
        })?
        .unwrap_or_else(|| {
            (0..32)
                .flat_map(|h| recall(g, s, h, head_slice(&q, h % 16, 128)))
                .collect()
        });
    let gamma = g.read(&format!("blk.{l}.ssm_norm.weight"), 0, 1)?;
    let gate: Vec<_> = packed[WIDE..]
        .iter()
        .map(|&z| g.lut(Lut::Sigmoid, z))
        .collect();
    let mut y = norm(g, &context, &gamma, 128);
    for (v, &w) in y.iter_mut().zip(&gate) {
        *v = g.mul(*v, w);
    }
    let output = g.linear(&format!("blk.{l}.ssm_out.weight"), 0, HIDDEN, &y)?;
    Ok(GdnTrace {
        conv,
        q,
        k,
        v,
        beta,
        decay,
        gate,
        context,
        output,
    })
}

fn rotate<T: Copy>(g: &impl Graph<T>, x: &mut [T], width: usize, phase: &[(T, T); 32]) {
    for row in x.chunks_exact_mut(width) {
        for (j, &(cos, sin)) in phase.iter().enumerate() {
            let (a, b) = (row[j], row[j + 32]);
            row[j] = g.sub(g.mul(a, cos), g.mul(b, sin));
            row[j + 32] = g.add(g.mul(a, sin), g.mul(b, cos));
        }
    }
}

pub(super) fn select<T: Copy>(
    g: &impl Graph<T>,
    q: &[T],
    blocks: &[Vec<T>],
    len: usize,
) -> Vec<usize> {
    if blocks.len() <= 512 {
        return (0..len).collect();
    }
    let scores: Vec<_> = blocks
        .iter()
        .map(|k| {
            let z = q
                .chunks_exact(128)
                .fold(g.constant(0), |a, h| g.add(a, g.relu(g.dot(h, k))));
            g.mul(z, g.constant(92682))
        })
        .collect();
    let mut chosen = g.top(&scores, 512);
    chosen.sort_unstable();
    chosen
        .into_iter()
        .flat_map(|j| j * 4..j * 4 + 4)
        .chain(blocks.len() * 4..len)
        .collect()
}

fn gqa<T: Copy>(
    g: &impl Graph<T>,
    s: &mut LayerState<T>,
    l: usize,
    x: &[T],
    pos: usize,
) -> Result<GqaTrace<T>> {
    let project = |key: &str, n| g.linear(&format!("blk.{l}.{key}.weight"), 0, n, x);
    let gamma = |key: &str| g.read(&format!("blk.{l}.{key}_norm.weight"), 0, 1);
    let packed = project("attn_q", 8192)?;
    let mut q = Vec::with_capacity(4096);
    let mut gate = Vec::with_capacity(4096);
    for head in packed.chunks_exact(512) {
        q.extend_from_slice(&head[..256]);
        gate.extend(head[256..].iter().map(|&z| g.lut(Lut::Sigmoid, z)));
    }
    let mut q = norm(g, &q, &gamma("attn_q")?, 256);
    let mut k = norm(g, &project("attn_k", 512)?, &gamma("attn_k")?, 256);
    let v = project("attn_v", 512)?;
    let phase = g.rope(pos);
    rotate(g, &mut q, 256, &phase);
    rotate(g, &mut k, 256, &phase);
    s.keys.push(k.clone());
    s.values.push(v.clone());
    let mut index_q = norm(
        g,
        &project("indexer.q_proj", 512)?,
        &gamma("indexer.q")?,
        128,
    );
    rotate(g, &mut index_q, 128, &phase);
    let index_k = project("indexer.k_proj", 128)?;
    s.index.push(index_k.clone());
    let key_weight = gamma("indexer.k")?;
    if s.index.len() == 4 {
        let pooled: Vec<_> = (0..128)
            .map(|i| {
                g.div_int(
                    s.index
                        .iter()
                        .fold(g.constant(0), |a, row| g.add(a, row[i])),
                    4,
                )
            })
            .collect();
        let mut key = norm(g, &pooled, &key_weight, 128);
        rotate(g, &mut key, 128, &g.rope(pos - 3));
        s.blocks.push(key);
        s.index.clear();
    }
    let selected = select(g, &index_q, &s.blocks, s.keys.len());
    let context = g
        .causal(Causal {
            query: &q,
            keys: &s.keys,
            values: &s.values,
            mixing: Mixing::Attention(&selected),
        })?
        .unwrap_or_else(|| {
            let mut context = Vec::with_capacity(4096);
            for (h, query) in q.chunks_exact(256).enumerate() {
                let scores: Vec<_> = selected
                    .iter()
                    .map(|&j| g.div_int(g.dot(query, head_slice(&s.keys[j], h / 8, 256)), 16))
                    .collect();
                let p = g.softmax(&scores);
                let mut col = Vec::with_capacity(p.len());
                for i in 0..256 {
                    col.clear();
                    col.extend(selected.iter().map(|&j| s.values[j][(h / 8) * 256 + i]));
                    context.push(g.dot(&p, &col));
                }
            }
            context
        });
    let y: Vec<_> = context
        .iter()
        .zip(&gate)
        .map(|(&v, &w)| g.mul(v, w))
        .collect();
    let output = g.linear(&format!("blk.{l}.attn_output.weight"), 0, HIDDEN, &y)?;
    Ok(GqaTrace {
        q,
        k,
        v,
        gate,
        index_q,
        index_k,
        selected,
        context,
        output,
    })
}

pub(super) fn layer<T: Copy>(
    g: &impl Graph<T>,
    state: &mut LayerState<T>,
    tokens: &[u32],
    layer: usize,
    input: Vec<T>,
) -> Result<FullLayerTrace<T>> {
    let ple = if layer == g.config().layer {
        g.stage("ple");
        Some(ple(g, &mut state.ple, tokens, &input)?)
    } else {
        None
    };
    let res = ple.as_ref().map_or(&input, |p| &p.output);
    g.stage("hc");
    let mut attn_hc = hc(g, &format!("blk.{layer}.hc_attn"), res, true)?;
    let (gdn, gqa) = if layer % 4 == 3 || layer == LAYERS {
        g.stage("gqa");
        let t = gqa(g, state, layer, &attn_hc.mixed, tokens.len() - 1)?;
        attn_hc.output = combine(g, res, &t.output, &attn_hc.inject);
        (None, Some(t))
    } else {
        g.stage("gdn");
        let t = gdn(g, state, layer, &attn_hc.mixed)?;
        attn_hc.output = combine(g, res, &t.output, &attn_hc.inject);
        (Some(t), None)
    };
    let mut ffn_hc = hc(g, &format!("blk.{layer}.hc_ffn"), &attn_hc.output, true)?;
    g.stage("moe");
    let moe = moe(g, layer, &ffn_hc.mixed)?;
    let output = combine(g, &attn_hc.output, &moe.output, &ffn_hc.inject);
    ffn_hc.output = output.clone();
    Ok(FullLayerTrace {
        layer,
        input,
        ple,
        attn_hc,
        gdn,
        gqa,
        ffn_hc,
        moe,
        output,
        linear: g.take_linear(),
    })
}

pub(super) fn head<T: Copy>(g: &impl Graph<T>, input: &[T]) -> Result<LmHeadTrace<T>> {
    mix_head(g, "output_hc", input)
}

fn mix_head<T: Copy>(g: &impl Graph<T>, prefix: &str, input: &[T]) -> Result<LmHeadTrace<T>> {
    g.stage("head");
    let mut mixer = hc(g, prefix, input, false)?;
    mixer.output = mixer.mixed.clone();
    let logits = g.linear("output.weight", 0, VOCAB, &mixer.mixed)?;
    let next_token_id = g.argmax(&logits)?;
    g.stage("end");
    Ok(LmHeadTrace {
        mixer,
        linear: g.take_linear(),
        logits,
        next_token_id,
    })
}

pub(super) struct State<T> {
    layers: [LayerState<T>; LAYERS],
    tokens: Vec<u32>,
}
impl<T> Default for State<T> {
    fn default() -> Self {
        Self {
            layers: std::array::from_fn(|_| LayerState::default()),
            tokens: vec![],
        }
    }
}

pub(super) fn step<T: Copy>(
    g: &impl Graph<T>,
    state: &mut State<T>,
    token_id: u32,
) -> Result<TokenTrace<T>> {
    let position = state.tokens.len();
    if token_id as usize >= VOCAB || position >= CONTEXT {
        return Err("Qwen4 token or position out of range".into());
    }
    state.tokens.push(token_id);
    g.stage("embedding");
    let embedding = g.read("token_embd.weight", token_id as usize, 1)?;
    let mut input = embedding.repeat(STREAMS);
    let mut layers = Vec::with_capacity(LAYERS);
    for (l, s) in state.layers.iter_mut().enumerate() {
        let t = layer(g, s, &state.tokens, l, input)?;
        input = t.output.clone();
        layers.push(t);
    }
    Ok(TokenTrace {
        token_id,
        position,
        embedding,
        layers,
        head: head(g, &input)?,
    })
}

/// GGUF packs [fc_embedding | fc_hidden] along the input dimension.
/// Advance a dedicated index/KV cache for each paired target residual.
pub(super) fn draft(g: &impl Graph<i32>, trace: &FullTrace, next: u32) -> Result<DraftTrace> {
    let mut s = LayerState::default();
    let mut ids = Vec::new();
    let mut last = None;
    let e_gamma = g.read("blk.40.nextn.enorm.weight", 0, 1)?;
    let h_gamma = g.read("blk.40.nextn.hnorm.weight", 0, 1)?;
    for (i, t) in trace.tokens.iter().enumerate() {
        let id = trace.tokens.get(i + 1).map_or(next, |v| v.token_id);
        let target = &t
            .layers
            .get(LAYERS - 1)
            .ok_or("missing target layer")?
            .output;
        if id as usize >= VOCAB || t.position != i || target.len() != WIDE {
            return Err("invalid draft input".into());
        }
        ids.push(id);
        let e = norm(
            g,
            &g.read("token_embd.weight", id as usize, 1)?,
            &e_gamma,
            HIDDEN,
        );
        let h = norm(g, target, &h_gamma, HIDDEN);
        let mut input = Vec::with_capacity(WIDE);
        for row in h.chunks_exact(HIDDEN) {
            let pair = [e.as_slice(), row].concat();
            input.extend(g.linear("blk.40.nextn.eh_proj.weight", 0, HIDDEN, &pair)?);
        }
        last = Some(layer(g, &mut s, &ids, LAYERS, input)?);
    }
    let layer = last.ok_or("empty draft prefix")?;
    let head = mix_head(g, "blk.40.nextn.hc_head", &layer.output)?;
    Ok(DraftTrace { layer, head })
}
