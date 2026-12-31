//! Unit-test fixture for finite-context integer MoE. One router, gate/up
//! projections and a concatenated down projection per layer. The sparse
//! matrix is block diagonal across layers. Never allocate its zero blocks.
use super::*;
use spliff_core::field::slots60;
use spliff_verify::pcs::{PcsKey, PCS_RANK};
use spliff_verify::terminal::{self, TerminalKey};
use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

pub const WIDTH: usize = 4;
pub const EXPERTS: usize = 4;
pub const TOP_K: usize = 2;
pub const VOCAB: usize = 8;
pub(crate) const X: usize = WIDTH + EXPERTS * WIDTH + EXPERTS;
pub(crate) const Y: usize = 3 * EXPERTS + WIDTH;
pub(crate) const WEIGHTS: usize = Y * WIDTH;
const MAGIC: &[u8; 8] = b"SCIMOE01";
// Public setup output, reproducible by running the authenticated importer
// below on the two pinned shards. No model weights are loaded by the reader.
const UD_KEY: &[u8] = include_bytes!("../../fixtures/qwen4/ud-submatrix.pub");

#[derive(Clone, Debug, Eq, PartialEq, Zeroize)]
pub struct LayerTrace {
    pub x: [i8; WIDTH],
    /// Router logits, interleaved gates and ups, then the down projection.
    pub y: [i32; Y],
    /// Descending score, smaller expert index first on ties.
    pub winners: [u8; TOP_K],
    pub cut: i32,
    pub margins: [u32; EXPERTS],
}

#[derive(Clone, Debug, Eq, PartialEq, Zeroize, ZeroizeOnDrop)]
pub struct TokenTraceStep {
    pub input_id: u8,
    pub output_id: u8,
    pub layers: Vec<LayerTrace>,
}

/// The public setup key. The PM60 image is of the signed coefficient bit
/// planes, not a digest of the GGUF bytes. Pin this key independently.
#[derive(Clone)]
pub struct ModelCommitment {
    pub(super) bits: usize,
    pub(super) layers: usize,
    pub(super) root: [Ring60; PCS_RANK],
    source: [u8; 32],
    key: Arc<OnceLock<TerminalKey>>,
}

impl ModelCommitment {
    pub(super) fn key(&self) -> &TerminalKey {
        self.key.get_or_init(|| {
            terminal::expand(&self.digest(), spliff_verify::DIRECT_TERMINAL_COLS).into()
        })
    }
    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = MAGIC.to_vec();
        v.extend([self.bits as u8, self.layers as u8]);
        v.extend(self.source);
        for x in self.root.as_flattened() {
            v.extend(x.to_le_bytes());
        }
        v
    }

    /// Decode the application key or select the pinned submatrix key by
    /// authenticating the complete UDPM60V1 catalog. The catalog alone
    /// contains no algebraic opening of the decoded integer coefficients.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bytes = if crate::unsloth_gguf::is_pinned_catalog(bytes) {
            UD_KEY
        } else {
            bytes
        };
        if bytes.len() != 42 + 8 * 64 * PCS_RANK || !bytes.starts_with(MAGIC) {
            return Err("invalid co-inference model key".into());
        }
        let bits = bytes[8] as usize;
        let layers = bytes[9] as usize;
        shape(bits, layers)?;
        let mut root = [[0; 64]; PCS_RANK];
        for (x, b) in root
            .as_flattened_mut()
            .iter_mut()
            .zip(bytes[42..].chunks_exact(8))
        {
            *x = u64::from_le_bytes(b.try_into()?);
            if *x >= P60 {
                return Err("noncanonical PM60 model image".into());
            }
        }
        Ok(Self {
            bits,
            layers,
            root,
            key: Default::default(),
            source: bytes[10..42].try_into()?,
        })
    }

    pub fn digest(&self) -> [u8; 32] {
        blake3::derive_key("spliff/co-inference/model/v1", &self.to_bytes())
    }
}

fn shape(bits: usize, layers: usize) -> Result<()> {
    if !matches!((bits, layers), (4, 1..=2) | (14, 1)) {
        return Err("unsupported integer MoE layout".into());
    }
    Ok(())
}

pub trait PrecommittedWeightBank {
    fn model_vk(&self) -> &ModelCommitment;
    /// Row-major signed weights, stored without the structural zeros.
    fn weights(&self) -> &[i16];
}

pub struct Checkpoint {
    vk: ModelCommitment,
    weights: Zeroizing<Vec<i16>>,
}

impl PrecommittedWeightBank for Checkpoint {
    fn model_vk(&self) -> &ModelCommitment {
        &self.vk
    }
    fn weights(&self) -> &[i16] {
        &self.weights
    }
}

pub(super) fn weight_bits(bits: usize, data: &[i16]) -> Result<Zeroizing<Vec<u64>>> {
    let mut words = Zeroizing::new(vec![0; (bits * data.len()).div_ceil(64)]);
    let mut out = crate::Row {
        data: &mut words,
        pos: 0,
    };
    let bound = 1i16 << (bits - 1);
    for &w in data {
        if !(-bound..bound).contains(&w) {
            return Err("weight out of range".into());
        }
        out.put(w as u64 & ((1 << bits) - 1), bits);
    }
    Ok(words)
}

impl Checkpoint {
    fn build(bits: usize, layers: usize, source: [u8; 32], weights: Vec<i16>) -> Result<Self> {
        shape(bits, layers)?;
        if weights.len() != layers * WEIGHTS {
            return Err("checkpoint length".into());
        }
        let words = weight_bits(bits, &weights)?;
        let slots = Zeroizing::new(
            words
                .iter()
                .map(|w| slots60(&std::array::from_fn::<_, 64, _>(|i| ((w >> i) & 1) as i64)))
                .collect::<Vec<_>>(),
        );
        let root = PcsKey::universal().commit_block_coeff(&slots);
        Ok(Self {
            vk: ModelCommitment {
                bits,
                layers,
                source,
                root,
                key: Default::default(),
            },
            weights: Zeroizing::new(weights),
        })
    }

    pub fn in_tree() -> Self {
        let source = blake3::derive_key("spliff/co-inference/moe-int4/v1", b"two layers");
        let mut data = [0; 2 * WEIGHTS];
        blake3::Hasher::new_keyed(&source)
            .finalize_xof()
            .fill(&mut data);
        Self::build(
            4,
            2,
            source,
            data.iter().map(|v| i16::from(v & 15) - 8).collect(),
        )
        .unwrap()
    }

    /// Import the integer submatrices from authenticated Unsloth slices.
    /// This is a reduced checkpoint, not a full Qwen inference claim.
    pub fn unsloth(path: &Path) -> Result<Self> {
        let (source, weights) = crate::unsloth_gguf::co_inference_weights(path)?;
        let model = Self::build(14, 1, source, weights)?;
        if model.vk.to_bytes() != UD_KEY {
            return Err("decoded GGUF coefficients disagree with pinned submatrix key".into());
        }
        Ok(model)
    }

    pub fn step(&self, input_id: u8) -> Result<TokenTraceStep> {
        evaluate(self, input_id)
    }
}

pub(super) fn embedding(input: u8) -> [i8; WIDTH] {
    // Fixed public token embeddings. No embedding lookup on the verifier.
    let mut x = [0; WIDTH];
    x.copy_from_slice(&blake3::derive_key("spliff/co-inference/embedding/v1", &[input])[..WIDTH]);
    x.map(|b| b as i8)
}

/// First X coordinate of this sparse matrix row.
pub(super) fn x_start(row: usize) -> usize {
    match row {
        0..EXPERTS => 0,
        _ if row < 3 * EXPERTS => WIDTH * (1 + (row - EXPERTS) / 2),
        _ => X - EXPERTS,
    }
}

pub(super) fn route(y: &[i32; Y]) -> ([u8; TOP_K], i32, [u32; EXPERTS]) {
    let keys: [i32; EXPERTS] = std::array::from_fn(|e| EXPERTS as i32 * y[e] - e as i32);
    let mut ids = [0u8, 1, 2, 3];
    ids.sort_unstable_by_key(|&e| -keys[e as usize]);
    let cut = keys[ids[TOP_K - 1] as usize];
    let margins = keys.map(|v| if v >= cut { v - cut } else { cut - v - 1 } as u32);
    (ids[..TOP_K].try_into().unwrap(), cut, margins)
}

pub(super) fn gated(gate: i32, up: i32, bits: usize) -> (i32, i32) {
    // Select a signed byte by a fixed arithmetic shift and truncation.
    let relu = i32::from((gate >> bits) as i8).max(0);
    let product = relu * i32::from((up >> bits) as i8);
    (relu, product)
}

pub(super) fn residual(x: i8, down: i32, bits: usize) -> i32 {
    i32::from(x) + i32::from((down >> (bits - 1)) as i8)
}

pub(super) fn evaluate(bank: &dyn PrecommittedWeightBank, input_id: u8) -> Result<TokenTraceStep> {
    let vk = bank.model_vk();
    if input_id as usize >= VOCAB || bank.weights().len() != vk.layers * WEIGHTS {
        return Err("token or matrix shape".into());
    }
    let mut x = embedding(input_id);
    let mut layers = Vec::with_capacity(vk.layers);
    for w in bank.weights().chunks_exact(WEIGHTS) {
        let dot = |row: usize, a: &[i8; WIDTH]| {
            w[row * WIDTH..][..WIDTH]
                .iter()
                .zip(a)
                .map(|(&u, &v)| i32::from(u) * i32::from(v))
                .sum()
        };
        let mut y = [0; Y];
        for (e, v) in y[..EXPERTS].iter_mut().enumerate() {
            *v = dot(e, &x);
        }
        let (winners, cut, margins) = route(&y);
        let mut hidden = [0; EXPERTS];
        for id in winners {
            let e = id as usize;
            let row = EXPERTS + 2 * e;
            y[row] = dot(row, &x);
            y[row + 1] = dot(row + 1, &x);
            hidden[e] = (gated(y[row], y[row + 1], vk.bits).1 >> 5) as i8;
        }
        for j in 0..WIDTH {
            y[3 * EXPERTS + j] = dot(3 * EXPERTS + j, &hidden);
        }
        layers.push(LayerTrace {
            x,
            y,
            winners,
            cut,
            margins,
        });
        x = std::array::from_fn(|j| (residual(x[j], y[3 * EXPERTS + j], vk.bits) >> 1) as i8);
    }
    let output_id = (0..3).fold(0, |id, j| id | (u8::from(x[j] < 0) << j));
    Ok(TokenTraceStep {
        input_id,
        output_id,
        layers,
    })
}
