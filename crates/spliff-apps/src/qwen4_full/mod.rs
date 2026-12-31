//! Pinned Qwen4-35B-A3B UD-Q4_K_M text graph. The catalog includes the
//! separate NextN draft head. Main logits use decoder blocks 0 through 39.
use crate::Result;
pub mod catalog_full;
pub mod circuit;
pub mod execution;
pub mod fixed;
pub mod forward_int;
mod graph;
pub mod prove;
mod weights;
pub use catalog_full::*;
pub use fixed::SCALE;
pub use forward_int::*;

pub const HIDDEN: usize = 2048;
pub const STREAMS: usize = 4;
pub const LAYERS: usize = 40;
pub const VOCAB: usize = 248320;
pub const CONTEXT: usize = 1 << 20;

pub enum Mixing<'a, T> {
    /// Per-token decay factors for all 32 DeltaNet heads.
    Delta(&'a [Vec<T>]),
    /// Chronological row indices selected by the GQA indexer.
    Attention(&'a [usize]),
}

pub struct Causal<'a, T> {
    pub query: &'a [T],
    pub keys: &'a [Vec<T>],
    pub values: &'a [Vec<T>],
    pub mixing: Mixing<'a, T>,
}

/// Integer execution hooks. Matrix scaling stays in the graph.
/// The key (name, first_row, raw.len()) is scoped to the pinned catalog root.
pub trait FullBackend {
    fn stage(&mut self, _name: &'static str) {}
    fn causal(&mut self, _rows: Causal<'_, i32>) -> Result<Option<Vec<i32>>> {
        Ok(None)
    }
    fn argmax(&mut self, logits: &[i32]) -> Result<u32> {
        logits
            .iter()
            .enumerate()
            .max_by_key(|&(i, &v)| (v, std::cmp::Reverse(i)))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| "empty logits".into())
    }
    fn matvec(
        &mut self,
        name: &str,
        first_row: usize,
        weights: &[i16],
        input: &[i32],
        raw: &mut [i64],
    ) -> Result<()>;
    fn cached_matvec(
        &mut self,
        _name: &str,
        _first_row: usize,
        _input: &[i32],
        _raw: &mut [i64],
    ) -> Result<bool> {
        Ok(false)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullTrace {
    pub model_root: [u8; 32],
    pub tokens: Vec<TokenTrace>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearTrace {
    pub name: String,
    pub first_row: usize,
    pub input: Vec<i32>,
    pub raw: Vec<i64>,
    pub shifts: Vec<u8>,
    pub output: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenTrace<T = i32> {
    pub token_id: u32,
    pub position: usize,
    pub embedding: Vec<T>,
    pub layers: Vec<FullLayerTrace<T>>,
    pub head: LmHeadTrace<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullLayerTrace<T = i32> {
    pub layer: usize,
    pub input: Vec<T>,
    pub ple: Option<PleTrace<T>>,
    pub attn_hc: HcTrace<T>,
    pub gdn: Option<GdnTrace<T>>,
    pub gqa: Option<GqaTrace<T>>,
    pub ffn_hc: HcTrace<T>,
    pub moe: MoeTrace<T>,
    pub output: Vec<T>,
    pub linear: Vec<LinearTrace>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleTrace<T = i32> {
    pub rows: Vec<usize>,
    pub embedding: Vec<T>,
    pub gates: Vec<T>,
    pub output: Vec<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HcTrace<T = i32> {
    pub norm: Vec<T>,
    pub mixed: Vec<T>,
    /// Four raw injection logits, empty for the final mixer.
    pub inject: Vec<T>,
    pub output: Vec<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdnTrace<T = i32> {
    pub conv: Vec<T>,
    pub q: Vec<T>,
    pub k: Vec<T>,
    pub v: Vec<T>,
    pub beta: Vec<T>,
    pub decay: Vec<T>,
    pub gate: Vec<T>,
    pub context: Vec<T>,
    pub output: Vec<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GqaTrace<T = i32> {
    pub q: Vec<T>,
    pub k: Vec<T>,
    pub v: Vec<T>,
    pub gate: Vec<T>,
    pub index_q: Vec<T>,
    /// Unpooled key, before normalization and rotation.
    pub index_k: Vec<T>,
    pub selected: Vec<usize>,
    pub context: Vec<T>,
    pub output: Vec<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeTrace<T = i32> {
    pub router: Vec<T>,
    pub experts: Vec<usize>,
    pub probabilities: Vec<T>,
    pub shared_gate: T,
    pub output: Vec<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LmHeadTrace<T = i32> {
    pub mixer: HcTrace<T>,
    pub linear: Vec<LinearTrace>,
    pub logits: Vec<T>,
    pub next_token_id: u32,
}

/// Separate NextN proposal. The main prediction does not depend on this head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftTrace {
    pub layer: FullLayerTrace,
    pub head: LmHeadTrace,
}
