const REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
const MAGIC: &[u8; 8] = b"Q4TEXT01";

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

// The full stream overflows usize on the Wasm target. Keep dimensions of
// individual files separate from global byte and bit offsets.
pub const COLUMN_BYTES: u64 = 1 << 21;

pub struct Geometry {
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

    pub fn padded_bits(&self) -> u64 {
        (self.weight_columns() + self.trace_columns()) * COLUMN_BYTES * 8
    }
}

// Q4ROWS01 uses a length and arity, the ASCII name, then for each
// tensor a three-byte dtype, one-byte rank and little-endian u32 axes.
pub fn geometry(parts: &[Part]) -> Geometry {
    const T: u64 = 64;
    const K: u64 = 8;
    const E: u64 = 256;
    const V: u64 = 248_320;
    const L: u64 = 40;
    let mut bytes = 8;
    let mut matrices = 0;
    let mut record = |name: &str, tensors: &[(u64, u64)]| {
        bytes += 4 + name.len() as u64;
        for &(rank, payload) in tensors {
            bytes += 4 + 4 * rank + payload;
        }
    };
    for weights in parts.windows(2) {
        let (w, scale) = (&weights[0], &weights[1]);
        let name = &w.name;
        if !scale.name.ends_with(".scale")
            || name == "embed_tokens.weight"
            || name.contains("ngram_embedding.")
        {
            continue;
        }
        let rows = scale.bytes as u64 / 4;
        let width = w.bytes as u64 / rows;
        if name.contains(".experts.") {
            matrices += E;
            let scale = if name.ends_with("gate_up_proj") {
                (2, T * 4)
            } else {
                (3, T * K * 4)
            };
            record(
                name,
                &[(3, T * K * width * 2), scale, (3, T * K * (rows / E) * 4)],
            );
        } else {
            matrices += 1;
            record(
                name.trim_end_matches(".weight"),
                &[(2, T * width), (2, T * 4), (2, T * rows * 4)],
            );
        }
    }
    for i in 0..L {
        record(
            &format!("layers.{i}.mlp.router"),
            &[(2, T * E * 4), (2, T * K)],
        );
        record(&format!("layers.{i}.streams"), &[(3, T * 4 * 2048 * 4)]);
    }
    record("scores", &[(2, 16 * V * 4)]);
    // Router keys and low limbs, one-hot ranks and membership, selected
    // values, adjacent gaps and one margin for each expert. Greedy uses
    // one key per logit and one margin per non-winner.
    let router = E * (56 + K + 1) + 40 * (K + K - 1 + E);
    let greedy = 32 * (2 * V - 1);
    Geometry {
        weight_bytes: parts.iter().map(|p| p.bytes as u64).sum(),
        projection_bytes: bytes,
        choice_bytes: L * T * router.div_ceil(8) + 16 * greedy.div_ceil(8),
        matrices,
    }
}
