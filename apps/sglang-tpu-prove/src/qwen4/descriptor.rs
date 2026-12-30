const REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
pub const MAGIC: &[u8; 8] = b"Q4TEXT02";
pub const LEGACY: &[u8; 8] = b"Q4TEXT01";
pub const BLOCK_BITS: usize = 256 * 256;
pub const BLOCK_BYTES: usize = BLOCK_BITS / 8;
pub const BLOCKS_PER_COLUMN: u64 = COLUMN_BYTES / BLOCK_BYTES as u64;
pub const KEY_LABEL: &str = "qwen4/text/shared bit blocks/v2";
pub const ROOT_LABEL: &str = "qwen4/text/weights/v2";
pub const TRACE_LABEL: &str = "qwen4/text/trace/v2";

pub struct Part {
    pub name: String,
    pub bytes: usize,
}

// All dimensions below are output-major. FP32 scales follow each quantized
// tensor. Integer lookup constants are i64, and other unquantized tensors
// (normalization, depthwise filters and time parameters) are f32.
pub fn layout() -> Vec<Part> {
    let mut parts = Vec::new();
    let mut add = |prefix: &str, suffix: &str, rows: usize, width: usize, bits: usize| {
        let name = format!("{prefix}{suffix}");
        let bytes = rows * width * bits / 8;
        parts.push(Part {
            name: name.clone(),
            bytes,
        });
        if bits <= 8 {
            parts.push(Part {
                name: format!("{name}.scale"),
                bytes: 4 * rows,
            });
        }
    };
    add("", "embed_tokens.weight", 248320, 2048, 8);
    for i in 0..40 {
        let layer = format!("layers.{i}.");
        if i == 1 {
            let p = format!("{layer}ple.");
            let e = format!("{p}ple_embedding.");
            for shard in 0..128 {
                // 16 prime-sized heads, padded to a multiple of 512 rows.
                add(
                    &e,
                    &format!("ngram_embedding.shard_{shard}.weight"),
                    1_250_028,
                    128,
                    4,
                );
            }
            add(&e, "layer_multipliers", 3, 1, 64);
            add(&e, "ngram_heads_offsets", 16, 1, 64);
            add(&e, "ngram_heads_vocab_sizes", 16, 1, 64);
            add(&p, "key_proj.weight", 8192, 2048, 8);
            add(&p, "value_proj.weight", 2048, 2048, 8);
            for norm in ["key", "query", "conv"] {
                add(&p, &format!("norm_{norm}.weight"), 8192, 1, 32);
            }
            add(&p, "conv1d.weight", 8192, 4, 32);
        }
        for block in ["attn", "mlp"] {
            let p = format!("{layer}{block}_hyper_connection.");
            add(&p, "hc_norm.weight", 8192, 1, 32);
            add(&p, "input_mix_weight_down.weight", 256, 8192, 8);
            add(&p, "input_mix_weight_up.weight", 8192, 256, 8);
            add(&p, "block_inject_weight.weight", 4, 8192, 8);
        }
        if i % 4 == 3 {
            let p = format!("{layer}self_attn.");
            for (proj, rows) in [
                ("q", 8192),
                ("k", 512),
                ("v", 512),
                ("indexer.index_qk", 640),
            ] {
                add(&p, &format!("{proj}_proj.weight"), rows, 2048, 8);
            }
            add(&p, "o_proj.weight", 2048, 4096, 8);
            for side in ["q", "k"] {
                add(&p, &format!("{side}_norm.weight"), 256, 1, 32);
                add(&p, &format!("indexer.{side}_layernorm.weight"), 128, 1, 32);
            }
        } else {
            let p = format!("{layer}linear_attn.");
            for (proj, rows) in [("qkv", 8192), ("z", 4096), ("a", 32), ("b", 32)] {
                add(&p, &format!("in_proj_{proj}.weight"), rows, 2048, 8);
            }
            add(&p, "out_proj.weight", 2048, 4096, 8);
            add(&p, "conv1d.weight", 8192, 4, 32);
            add(&p, "A_log", 32, 1, 32);
            add(&p, "dt_bias", 32, 1, 32);
            add(&p, "norm.weight", 128, 1, 32);
        }
        let p = format!("{layer}mlp.");
        add(&p, "gate.weight", 256, 2048, 8);
        add(&p, "shared_expert_gate.weight", 1, 2048, 8);
        for proj in ["gate", "up"] {
            add(
                &p,
                &format!("shared_expert.{proj}_proj.weight"),
                512,
                2048,
                8,
            );
        }
        add(&p, "shared_expert.down_proj.weight", 2048, 512, 8);
        add(&p, "experts.gate_up_proj", 256 * 1024, 2048, 4);
        add(&p, "experts.down_proj", 256 * 2048, 512, 4);
    }
    let p = "hyper_connection_mixer.";
    add(p, "hc_norm.weight", 8192, 1, 32);
    add(p, "input_mix_weight_down.weight", 256, 8192, 8);
    add(p, "input_mix_weight_up.weight", 8192, 256, 8);
    add("", "lm_head.weight", 248320, 2048, 8);
    parts
}

pub fn header(parts: &[Part]) -> Vec<u8> {
    let mut bytes = legacy_header(parts);
    bytes[..8].copy_from_slice(MAGIC);
    bytes
}

pub fn legacy_header(parts: &[Part]) -> Vec<u8> {
    let mut hash = blake3::Hasher::new_derive_key("sglang/qwen4/weight-layout/v1");
    hash.update(REVISION.as_bytes());
    for p in parts {
        hash.update(p.name.as_bytes());
        hash.update(&[0]);
        hash.update(&(p.bytes as u64).to_le_bytes());
    }
    let mut bytes = LEGACY.to_vec();
    for v in [40u32, 2048, 16, 2, 256, 8, 248320] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(hash.finalize().as_bytes());
    bytes
}

// The full stream overflows usize on the Wasm target. Keep dimensions of
// individual files separate from global byte and bit offsets.
pub const COLUMN_BYTES: u64 = 1 << 21;

pub struct Geometry {
    pub trace: TracePlan,
    pub weight_bytes: u64,
    pub projection_bytes: u64,
    pub choice_bytes: u64,
    pub matrices: u64,
}

impl Geometry {
    pub fn weight_columns(&self) -> u64 {
        self.weight_bytes.div_ceil(COLUMN_BYTES)
    }

    pub fn trace_columns(&self) -> u64 {
        (self.projection_bytes + self.choice_bytes).div_ceil(COLUMN_BYTES)
    }

    pub fn weight_blocks(&self) -> u64 {
        self.weight_columns() * BLOCKS_PER_COLUMN
    }

    pub fn trace_blocks(&self) -> u64 {
        self.trace_columns() * BLOCKS_PER_COLUMN
    }

    pub fn padded_bits(&self) -> u64 {
        (self.weight_columns() + self.trace_columns()) * COLUMN_BYTES * 8
    }
}

// Byte offsets below refer to the original streamed files, before padding.
// The projection stream follows execution order, which differs from the
// tensor order in the weight commitment (notably DeltaNet b, a and z).
#[derive(Debug)]
pub struct Projection {
    pub name: String,
    pub weight: u64,
    pub scale: u64,
    pub rows: u32,
    pub width: u32,
    pub experts: u32,
    pub inputs: u64,
    pub input_scales: u64,
    pub products: u64,
}

#[derive(Debug)]
pub struct Router {
    pub probabilities: u64,
    pub ranks: u64,
    pub choices: u64,
}

#[derive(Default)]
pub struct TracePlan {
    pub headers: Vec<(u64, Vec<u8>)>,
    pub projections: Vec<Projection>,
    pub routers: Vec<Router>,
    pub streams: Vec<u64>,
    pub scores: u64,
    pub bytes: u64,
}

const T: u32 = 64;
const K: u32 = 8;
const E: u32 = 256;
const V: u32 = 248320;
const U8: &[u8; 3] = b"|u1";
const FP32: &[u8; 3] = b"<f4";
const I32: &[u8; 3] = b"<i4";
// Rank factors and IDs, scores, ranked keys and gaps, membership,
// comparison margins and seven modular power steps per rank.
pub const ROUTER_BYTES: u64 = (8 * (32 + 8) + 256 * 32 + 15 * 40 + 256 * 41 + 8 * 7 * 26) / 8;
pub const GREEDY_BYTES: u64 = 4 * (V as u64 - 1);

impl TracePlan {
    fn header(&mut self, h: Vec<u8>) {
        self.headers.push((self.bytes, h));
        self.bytes += self.headers.last().unwrap().1.len() as u64;
    }

    fn record(&mut self, name: &str, count: u16) {
        let mut h = (name.len() as u16).to_le_bytes().to_vec();
        h.extend(count.to_le_bytes());
        h.extend(name.as_bytes());
        self.header(h);
    }

    fn field(&mut self, dtype: &[u8; 3], axes: &[u32]) -> u64 {
        let mut h = dtype.to_vec();
        h.push(axes.len() as u8);
        for &axis in axes {
            h.extend(axis.to_le_bytes());
        }
        self.header(h);
        let start = self.bytes;
        let elements = axes.iter().map(|&a| u64::from(a)).product::<u64>();
        self.bytes += elements * if dtype == U8 { 1 } else { 4 };
        start
    }

    fn build(parts: &[Part]) -> Self {
        let mut offset = 0u64;
        let mut matrices = std::collections::BTreeMap::new();
        for (i, w) in parts.iter().enumerate() {
            if let Some(scale) = parts.get(i + 1).filter(|s| s.name.ends_with(".scale")) {
                if !w.name.starts_with("embed_tokens.") && !w.name.contains("ngram_embedding.") {
                    let name = w.name.trim_end_matches(".weight");
                    let experts = if name.contains(".experts.") { E } else { 1 };
                    let rows = scale.bytes / 4;
                    let width = w.bytes / rows * if experts == E { 2 } else { 1 };
                    assert!(matrices
                        .insert(
                            name,
                            (
                                offset,
                                offset + w.bytes as u64,
                                rows as u32 / experts,
                                width as u32,
                                experts
                            )
                        )
                        .is_none());
                }
            }
            offset += w.bytes as u64;
        }
        let mut plan = Self::default();
        plan.header(b"Q4ROWS01".to_vec());
        let mut project = |p: &mut Self, name: String| {
            let (weight, scale, rows, width, experts) = matrices.remove(name.as_str()).unwrap();
            p.record(&name, 3);
            let (inputs, input_scales, products) = if experts == 1 {
                (
                    p.field(U8, &[T, width]),
                    p.field(FP32, &[T, 1]),
                    p.field(I32, &[T, rows]),
                )
            } else {
                let q = p.field(U8, &[T, K, width]);
                let s = if name.ends_with("gate_up_proj") {
                    p.field(FP32, &[T, 1])
                } else {
                    p.field(FP32, &[T, K, 1])
                };
                (q, s, p.field(I32, &[T, K, rows]))
            };
            p.projections.push(Projection {
                name,
                weight,
                scale,
                rows,
                width,
                experts,
                inputs,
                input_scales,
                products,
            });
        };
        for layer in 0..40 {
            let prefix = format!("layers.{layer}.");
            if layer == 1 {
                for x in ["key_proj", "value_proj"] {
                    project(&mut plan, format!("{prefix}ple.{x}"));
                }
            }
            for side in ["attn", "mlp"] {
                for x in [
                    "input_mix_weight_down",
                    "input_mix_weight_up",
                    "block_inject_weight",
                ] {
                    project(&mut plan, format!("{prefix}{side}_hyper_connection.{x}"));
                }
                if side == "attn" {
                    let (block, names) = if layer % 4 == 3 {
                        (
                            "self_attn",
                            [
                                "q_proj",
                                "k_proj",
                                "v_proj",
                                "indexer.index_qk_proj",
                                "o_proj",
                            ],
                        )
                    } else {
                        (
                            "linear_attn",
                            [
                                "in_proj_qkv",
                                "in_proj_b",
                                "in_proj_a",
                                "in_proj_z",
                                "out_proj",
                            ],
                        )
                    };
                    for x in names {
                        project(&mut plan, format!("{prefix}{block}.{x}"));
                    }
                }
            }
            project(&mut plan, format!("{prefix}mlp.gate"));
            plan.record(&format!("{prefix}mlp.router"), 2);
            let probabilities = plan.field(FP32, &[T, E]);
            let ranks = plan.field(U8, &[T, K]);
            plan.routers.push(Router {
                probabilities,
                ranks,
                choices: layer * 64 * ROUTER_BYTES,
            });
            for x in [
                "experts.gate_up_proj",
                "experts.down_proj",
                "shared_expert.gate_proj",
                "shared_expert.up_proj",
                "shared_expert.down_proj",
                "shared_expert_gate",
            ] {
                project(&mut plan, format!("{prefix}mlp.{x}"));
            }
            plan.record(&format!("{prefix}streams"), 1);
            let streams = plan.field(FP32, &[T, 4, 2048]);
            plan.streams.push(streams);
        }
        for x in ["input_mix_weight_down", "input_mix_weight_up"] {
            project(&mut plan, format!("hyper_connection_mixer.{x}"));
        }
        project(&mut plan, "lm_head".into());
        plan.record("scores", 1);
        plan.scores = plan.field(FP32, &[16, V]);
        assert!(matrices.is_empty());
        plan
    }
}

pub fn geometry(parts: &[Part]) -> Geometry {
    let trace = TracePlan::build(parts);
    Geometry {
        weight_bytes: parts.iter().map(|p| p.bytes as u64).sum(),
        projection_bytes: trace.bytes,
        choice_bytes: 40 * 64 * ROUTER_BYTES + 16 * GREEDY_BYTES,
        matrices: trace.projections.iter().map(|p| u64::from(p.experts)).sum(),
        trace,
    }
}
// The small integer relation has its own layout digest and public shape.
// It uses a single 256-ring weight block, with separately padded activations.
pub const SMALL_VOCAB: usize = 16;
pub const SMALL_EXPERTS: usize = 16;
pub const SMALL_K: usize = 8;

pub fn small_layout() -> Vec<Part> {
    let mut parts = Vec::new();
    let mut add = |name: String, bytes: usize| parts.push(Part { name, bytes });
    add("embed_tokens.weight".into(), SMALL_VOCAB * 2);
    for layer in 0..2 {
        add(format!("layers.{layer}.mlp.gate.weight"), SMALL_EXPERTS * 2);
        add(
            format!("layers.{layer}.mlp.experts.down_proj"),
            SMALL_EXPERTS * 2,
        );
    }
    add("lm_head.weight".into(), SMALL_VOCAB * 2);
    parts
}

pub fn small_header() -> Vec<u8> {
    let mut h = blake3::Hasher::new_derive_key("sglang/qwen4/two-layer-integer/v2");
    for p in small_layout() {
        h.update(p.name.as_bytes());
        h.update(&[0]);
        h.update(&(p.bytes as u64).to_le_bytes());
    }
    let mut bytes = MAGIC.to_vec();
    for n in [2, 2, 1, 1, SMALL_EXPERTS, SMALL_K, SMALL_VOCAB] {
        bytes.extend((n as u32).to_le_bytes());
    }
    bytes.extend(h.finalize().as_bytes());
    bytes
}
