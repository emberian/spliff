//! Integer MoE key derivation from the two pinned GGUF shards.
use super::{catalog::Catalog, *};
use crate::co_inference::dense::{HIDDEN, INTER};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

// SHA-256 of the 40 ffn_gate_inp.weight tensors concatenated in layer
// order. These F32 tensors aren't in the expert projection catalog.
const ROUTERS: &str = "3f955f2cc6452bf988faeb552289560412f65ff4ded6511425873562ed8826bf";

/// All integer coefficients have scale 1/256. Even 2048 products of
/// -128 and -31 fit strictly inside a signed 24-bit accumulator.
fn quantize(value: f32) -> i8 {
    (value * 256.).round().clamp(-31., 31.) as i8
}

pub struct IntegerBank {
    model: Model,
    catalog: Catalog,
    routers: Vec<Vec<i8>>,
}

impl IntegerBank {
    pub fn open(path: &Path) -> Result<Self> {
        let root = co_inference_root(path)?;
        let model = Model::open(root)?;
        let catalog = Catalog::load(root)?;
        let mut digest = Sha256::new();
        let mut routers = Vec::with_capacity(LAYERS);
        let mut f = File::open(&model.paths[0])?;
        let mut bytes = vec![0; 4 * HIDDEN * EXPERTS];
        for layer in 0..LAYERS {
            let name = format!("blk.{layer}.ffn_gate_inp.weight");
            let t = model.tensors.get(&name).ok_or("missing Qwen router")?;
            if t.shard != 0 || t.dims != [HIDDEN, EXPERTS] || t.kind != Kind::F32 {
                return Err("invalid Qwen router".into());
            }
            f.seek(SeekFrom::Start(t.offset))?;
            f.read_exact(&mut bytes)?;
            digest.update(&bytes);
            routers.push(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| quantize(f32::from_le_bytes(b)))
                    .collect(),
            );
        }
        if format!("{:x}", digest.finalize()) != ROUTERS {
            return Err("Qwen router key mismatch".into());
        }
        Ok(Self {
            model,
            catalog,
            routers,
        })
    }

    pub fn router(&self, layer: usize) -> Result<&[i8]> {
        Ok(self.routers.get(layer).ok_or("invalid router layer")?)
    }

    /// Row-major gate, up, down in that order, including every GGML group scale and minimum.
    pub fn expert(&self, layer: usize, id: usize) -> Result<Vec<i8>> {
        if layer >= LAYERS || id > SHARED {
            return Err("invalid expert coordinate".into());
        }
        let mut weights = Vec::with_capacity(3 * HIDDEN * INTER);
        for p in 0..3 {
            let (kind, bytes) = self.catalog.read(&self.model, layer, id, p)?;
            let (n, size) = kind.layout();
            for raw in bytes.chunks_exact(size) {
                let block = blocks::Block::decode(kind, raw);
                weights.extend((0..n).map(|i| quantize(block.coefficient(i))));
            }
        }
        Ok(weights)
    }

    /// Router followed by 256 routed experts and the shared expert, layer-major.
    pub fn public_key(&self) -> Result<Vec<u8>> {
        let mut key = b"Q4MOE001".to_vec();
        for layer in 0..LAYERS {
            key.extend(Self::image(self.router(layer)?));
            let hashes = (0..=SHARED)
                .into_par_iter()
                .map(|id| self.expert(layer, id).map(|w| Self::image(&w)))
                .collect::<Result<Vec<_>>>()?;
            key.extend_from_slice(hashes.as_flattened());
        }
        Ok(key)
    }

    pub(crate) fn image(weights: &[i8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("spliff/qwen4/integer-matrix/v1");
        for chunk in weights.as_chunks::<1024>().0 {
            h.update(&chunk.map(|x| x as u8));
        }
        debug_assert!(weights.len().is_multiple_of(1024));
        h.finalize().into()
    }
}
