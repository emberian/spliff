//! Offline commitment to the pinned Qwen4 text checkpoint. The ordinary
//! SPINT4-3 verifier does not implement this graph. Keep the wire domains
//! disjoint, including for weights with equal padded column counts.
use crate::{
    backend, metal, millis,
    ntt::{hide, Key, BLIND, C},
    outer::{cm_digits, Root},
    save, Result,
};
use std::{
    fs::{self, File},
    io::{BufWriter, Read, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
    time::Instant,
};

const REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
const H: usize = 1 << 24; // bits per column
const BATCH: usize = 32;
const MAGIC: &[u8; 8] = b"Q4TEXT01";

struct Part {
    name: String,
    bytes: usize,
}

// All dimensions below are output-major. FP32 scales follow each quantized
// tensor. Integer lookup constants are i64, and other unquantized tensors
// (normalization, depthwise filters and time parameters) are f32.
fn layout() -> Vec<Part> {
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

pub fn describe() {
    for part in layout() {
        println!("{}\t{}", part.bytes, part.name);
    }
}

fn header(parts: &[Part]) -> Vec<u8> {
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

fn private_words(writer: &mut impl Write, values: &[i64]) -> Result<()> {
    for &v in values {
        writer.write_all(&i16::try_from(v)?.to_le_bytes())?;
    }
    Ok(())
}

// The bit index in this layout is 8 * byte_offset + little_endian_bit.
// A file can cross any number of batch boundaries. Only the last column
// is padded. Blinders and root opening data stay in the private directory.
pub fn setup(src: &Path, dest: &Path) -> Result<()> {
    if !cfg!(all(
        target_os = "linux",
        target_endian = "little",
        target_pointer_width = "64"
    )) {
        return Err("requires a 64-bit little-endian Linux prover".into());
    }
    backend::require_gpu_commit()?;
    let parts = layout();
    for p in &parts {
        let meta = fs::symlink_metadata(src.join(&p.name))?;
        if !meta.is_file() || meta.len() != p.bytes as u64 {
            return Err(format!("invalid tensor file {}", p.name).into());
        }
    }
    fs::DirBuilder::new().mode(0o700).create(dest)?;
    let file = fs::OpenOptions::new()
        .mode(0o600)
        .create_new(true)
        .write(true)
        .open(dest.join("private"))?;
    let mut writer = BufWriter::new(file);
    let mut public = header(&parts);
    let start = Instant::now();
    let key = Key::new("qwen4/text/bit columns/v1", H + BLIND);
    let bytes: usize = parts.iter().map(|p| p.bytes).sum();
    let columns = bytes.div_ceil(H / 8);
    let mut digits = Vec::with_capacity(columns * 4 * C + BLIND);
    let mut buf = vec![0u8; BATCH * H / 8];
    let mut used = 0;
    let mut commit = |buf: &[u8]| -> Result<()> {
        let words: Vec<u32> = buf
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut blinds = vec![vec![]; buf.len() / (H / 8)];
        for blind in &mut blinds {
            hide(blind);
            private_words(&mut writer, blind)?;
        }
        digits.extend(cm_digits(&metal::commit(&key, &words, &blinds, None)));
        Ok(())
    };
    for p in &parts {
        let mut input = File::open(src.join(&p.name))?;
        let mut left = p.bytes;
        while left != 0 {
            let count = left.min(buf.len() - used);
            input.read_exact(&mut buf[used..used + count])?;
            used += count;
            left -= count;
            if used == buf.len() {
                commit(&buf)?;
                used = 0;
            }
        }
        if input.read(&mut [0u8])? != 0 {
            return Err("tensor grew during setup".into());
        }
    }
    if used != 0 {
        let end = used.next_multiple_of(H / 8);
        buf[used..end].fill(0);
        commit(&buf[..end])?;
    }
    assert_eq!(digits.len(), columns * 4 * C);
    let root = Root::seal("qwen4/text/weights/v1", digits, true);
    let offline_ms = millis(start);
    private_words(&mut writer, &root.data)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    for word in root.image {
        public.extend(word.to_le_bytes());
    }
    let size = save(&dest.join("qwen4_35b.model"), &public)?;
    println!("{{\"offline_ms\":{offline_ms:.3},\"model_bytes\":{size},\"weight_stream_bytes\":{bytes},\"columns\":{columns},\"kernels\":{}}}", backend::report());
    Ok(())
}

#[test]
fn full_layout() {
    let parts = layout();
    let names: std::collections::BTreeSet<_> = parts.iter().map(|p| &p.name).collect();
    assert_eq!(names.len(), parts.len());
    assert_eq!(
        names.iter().filter(|s| !s.ends_with(".scale")).count(),
        1102
    );
    assert_eq!(header(&parts).len() + 8 * C, 14_404);
    assert_eq!(
        parts
            .iter()
            .filter(|p| p.name.contains(".experts.") && !p.name.ends_with(".scale"))
            .map(|p| p.bytes)
            .sum::<usize>(),
        40 * 256 * 3 * 512 * 2048 / 2
    );
    assert!(!header(&parts).starts_with(b"SPINT4-3"));
}
