const REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
const MAGIC: &[u8; 8] = b"Q4TEXT02";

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
    let mut hash = blake3::Hasher::new_derive_key("sglang/qwen4/weight-layout/v1");
    hash.update(REVISION.as_bytes());
    for p in parts {
        hash.update(p.name.as_bytes());
        hash.update(&[0]);
        hash.update(&(p.bytes as u64).to_le_bytes());
    }
    let mut bytes = MAGIC.to_vec();
    for v in [40u32, 2048, 16, 2, 256, 8, 248320] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(hash.finalize().as_bytes());
    bytes
}

pub struct Geometry {
    pub trace: TracePlan,
    #[cfg(test)]
    pub weight_bytes: u64,
    pub projection_bytes: u64,
}

// Byte offsets below refer to the original streamed files, before padding.
// The projection stream follows execution order, which differs from the
// tensor order in the weight commitment (notably DeltaNet b, a and z).
#[derive(Debug)]
pub struct Projection {
    pub name: String,
    pub rows: u32,
    pub width: u32,
    pub experts: u32,
    pub inputs: u64,
    pub products: u64,
}

#[derive(Debug)]
pub struct Router {
    pub probabilities: u64,
    pub ranks: u64,
}

#[derive(Default)]
pub struct TracePlan {
    pub headers: Vec<(u64, Vec<u8>)>,
    pub projections: Vec<Projection>,
    pub routers: Vec<Router>,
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
        let mut matrices = std::collections::BTreeMap::new();
        for (i, w) in parts.iter().enumerate() {
            if let Some(scale) = parts.get(i + 1).filter(|s| s.name.ends_with(".scale")) {
                if !w.name.starts_with("embed_tokens.") && !w.name.contains("ngram_embedding.") {
                    let name = w.name.trim_end_matches(".weight");
                    let experts = if name.contains(".experts.") { E } else { 1 };
                    let rows = scale.bytes / 4;
                    let width = w.bytes / rows * if experts == E { 2 } else { 1 };
                    assert!(matrices
                        .insert(name, (rows as u32 / experts, width as u32, experts))
                        .is_none());
                }
            }
        }
        let mut plan = Self::default();
        plan.header(b"Q4ROWS01".to_vec());
        let mut project = |p: &mut Self, name: String| {
            let (rows, width, experts) = matrices.remove(name.as_str()).unwrap();
            p.record(&name, 3);
            let (inputs, products) = if experts == 1 {
                let q = p.field(U8, &[T, width]);
                let _ = p.field(FP32, &[T, 1]);
                (q, p.field(I32, &[T, rows]))
            } else {
                let q = p.field(U8, &[T, K, width]);
                if name.ends_with("gate_up_proj") {
                    let _ = p.field(FP32, &[T, 1]);
                } else {
                    let _ = p.field(FP32, &[T, K, 1]);
                }
                (q, p.field(I32, &[T, K, rows]))
            };
            p.projections.push(Projection {
                name,
                rows,
                width,
                experts,
                inputs,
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
            let _ = plan.field(FP32, &[T, 4, 2048]);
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
        #[cfg(test)]
        weight_bytes: parts.iter().map(|p| p.bytes as u64).sum(),
        projection_bytes: trace.bytes,
        trace,
    }
}
