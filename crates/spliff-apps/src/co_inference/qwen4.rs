//! Qwen4-35B-A3B integer MoE blocks. One folded PM60 opening covers the
//! chronological routers and the stable expert-major table. The public
//! boundary of each block is an input vector, routing order and mixed output.
//! Attention, float conversion and token sampling are external.
pub use super::dense::{EXPERTS, HIDDEN, INTER, SHARED, TOP};
use super::{
    dense::{transpose64, Buckets, Call, HEADER, X},
    supported, CoInferenceReceipt,
};
use crate::{unsloth_gguf::IntegerBank, Result};
use rayon::prelude::*;
use spliff_core::{SpliffProof, TerminalProfile};
use std::{io::Read, sync::OnceLock};
use zeroize::ZeroizeOnDrop;

mod circuit;
mod packed;
mod projection;
#[cfg(test)]
mod tests;

pub use circuit::check_receipt_layout;
pub use projection::SharedDown;

pub const LAYERS: usize = 40;
pub const VOCAB: u32 = 248_320;
pub const CALLS: usize = TOP + 1;
pub const ROUTER: usize = SHARED + 1;
const STRIDE: usize = ROUTER + 1;
const OUTPUTS: usize = 2 * INTER + HIDDEN;
const MAGIC: &[u8; 8] = b"Q4LOG001";
const KEY: &[u8; 8 + LAYERS * STRIDE * 32] = include_bytes!("../../fixtures/qwen4/ud-moe.pub");
const TOKEN_HEADER: usize = 8 + 8 + 4 + 1;
/// Bytes per token in the q8 stream read by `Session::read`.
pub const TRACE_RECORD: usize = TOKEN_HEADER + LAYERS * HIDDEN;
const RECORD: usize = TOKEN_HEADER + LAYERS * (HIDDEN + TOP + 4 * HIDDEN);
pub const MAX_STATEMENT: usize = 40usize.saturating_add(65536usize.saturating_mul(RECORD));
pub const MAX_RECEIPT: usize = 16 << 20;

pub fn model_key() -> &'static [u8] {
    KEY
}
pub fn model_digest() -> [u8; 32] {
    static ID: OnceLock<[u8; 32]> = OnceLock::new();
    *ID.get_or_init(|| blake3::derive_key("spliff/qwen4/integer/v1", KEY))
}

/// An untrusted provider of public matrix openings. The verifier authenticates
/// every used coefficient against the embedded full catalog before projection.
pub trait Matrices: Sync {
    fn load(&self, layer: usize, expert: usize) -> Result<Vec<i8>>;
}

impl Matrices for IntegerBank {
    fn load(&self, layer: usize, expert: usize) -> Result<Vec<i8>> {
        if expert == ROUTER {
            Ok(self.router(layer)?.to_vec())
        } else {
            self.expert(layer, expert)
        }
    }
}

fn matrix(bank: &dyn Matrices, layer: usize, expert: usize) -> Result<Vec<i8>> {
    let size = if expert == ROUTER {
        EXPERTS * HIDDEN
    } else {
        3 * HIDDEN * INTER
    };
    let index = layer * STRIDE + if expert == ROUTER { 0 } else { 1 + expert };
    let w = bank.load(layer, expert)?;
    if w.len() != size || KEY[8 + 32 * index..][..32] != IntegerBank::image(&w) {
        return Err(
            format!("invalid integer matrix opening at layer {layer}, expert {expert}").into(),
        );
    }
    Ok(w)
}

#[derive(Clone, Debug, ZeroizeOnDrop)]
pub struct ExpertTrace {
    pub gate: Vec<i32>,
    pub up: Vec<i32>,
    pub hidden: Vec<i8>,
    pub down: Vec<i32>,
}
#[derive(Clone, Debug, ZeroizeOnDrop)]
pub struct LayerTrace {
    pub input: Vec<i8>,
    pub scores: Vec<i32>,
    pub winners: [u8; TOP],
    /// Top-eight in rank order, then shared.
    pub experts: Vec<ExpertTrace>,
    pub output: Vec<i32>,
}

fn matvec(w: &[i8], x: &[i8]) -> Vec<i32> {
    w.chunks_exact(x.len())
        .map(|r| {
            r.iter()
                .zip(x)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum()
        })
        .collect()
}

// The low 24 product bits agree for signed and unsigned multiplication.
// Extract a signed byte after a fixed 16-bit arithmetic shift.
fn hidden(gate: i32, up: i32) -> i8 {
    ((i64::from(gate.max(0)) * i64::from(up)) >> 16) as i8
}

fn mix(rank: usize) -> i32 {
    if rank == TOP {
        4
    } else {
        1
    }
}

impl LayerTrace {
    pub fn execute(bank: &dyn Matrices, layer: usize, input: &[i8]) -> Result<Self> {
        if input.len() != HIDDEN || layer >= LAYERS {
            return Err("Qwen layer input shape".into());
        }
        let scores = matvec(&matrix(bank, layer, ROUTER)?, input);
        let winners = Buckets::route(&scores)?.winners()[0];
        let experts = (0..CALLS)
            .into_par_iter()
            .map(|rank| -> Result<_> {
                let id = winners.get(rank).map_or(SHARED, |&e| e as usize);
                let w = matrix(bank, layer, id)?;
                let (gate, rest) = w.split_at(HIDDEN * INTER);
                let (up, down) = rest.split_at(HIDDEN * INTER);
                let gate = matvec(gate, input);
                let up = matvec(up, input);
                let hidden: Vec<_> = gate.iter().zip(&up).map(|(&g, &u)| hidden(g, u)).collect();
                let down = matvec(down, &hidden);
                Ok(ExpertTrace {
                    gate,
                    up,
                    hidden,
                    down,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let output = (0..HIDDEN)
            .map(|i| {
                experts
                    .iter()
                    .enumerate()
                    .map(|(r, e)| mix(r) * e.down[i])
                    .sum()
            })
            .collect();
        Ok(Self {
            input: input.to_vec(),
            scores,
            winners,
            experts,
            output,
        })
    }

    fn validate(&self) -> Result<()> {
        let valid =
            |x: &[i32], n| x.len() == n && x.iter().all(|v| (-8388608..8388608).contains(v));
        if self.input.len() != HIDDEN
            || !valid(&self.scores, EXPERTS)
            || self.winners != Buckets::route(&self.scores)?.winners()[0]
            || self.experts.len() != CALLS
            || self.output.len() != HIDDEN
        {
            return Err("invalid Qwen shape or router".into());
        }
        for e in &self.experts {
            if !valid(&e.gate, INTER)
                || !valid(&e.up, INTER)
                || !valid(&e.down, HIDDEN)
                || e.hidden.len() != INTER
                || (0..INTER).any(|j| e.hidden[j] != hidden(e.gate[j], e.up[j]))
            {
                return Err("invalid expert projection shape or activation".into());
            }
        }
        if (0..HIDDEN).any(|i| {
            self.experts
                .iter()
                .enumerate()
                .map(|(r, e)| mix(r) * e.down[i])
                .sum::<i32>()
                != self.output[i]
        }) {
            return Err("invalid expert mixture".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub sequence: u64,
    pub position: u64,
    pub id: u32,
}

#[derive(Default)]
pub struct Session {
    layers: Vec<LayerTrace>,
    tokens: Vec<(Token, bool)>,
}
impl Session {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn push_layer(&mut self, layer: usize, trace: LayerTrace) -> Result<()> {
        if self.len() >= 65536
            || layer >= LAYERS
            || self.layers.len() != self.len() * LAYERS + layer
        {
            return Err("out of order Qwen layer".into());
        }
        trace.validate()?;
        self.layers.push(trace);
        Ok(())
    }

    pub fn commit(&mut self, token: Token) -> Result<()> {
        if self.layers.len() != (self.len() + 1) * LAYERS || !valid_token(self.tokens.last(), token)
        {
            return Err("incomplete or out of order Qwen token".into());
        }
        self.tokens.push((token, false));
        Ok(())
    }

    pub fn pause(&mut self) -> Result<()> {
        if self.layers.len() != self.len() * LAYERS {
            return Err("partial Qwen token".into());
        }
        if let Some(last) = self.tokens.last_mut() {
            last.1 = true;
        }
        Ok(())
    }

    pub fn rollback_to(&mut self, keep: usize) -> Result<()> {
        if keep > self.len() || self.tokens[keep..].iter().any(|t| t.1) {
            return Err("invalid Qwen rollback".into());
        }
        self.tokens.truncate(keep);
        self.layers.truncate(keep * LAYERS);
        Ok(())
    }

    pub fn statement(&self) -> Result<Vec<u8>> {
        if self.is_empty() || self.layers.len() != self.len() * LAYERS {
            return Err("expected complete 40-layer tokens".into());
        }
        let mut stmt = MAGIC.to_vec();
        stmt.extend(model_digest());
        for (i, (token, end)) in self.tokens.iter().enumerate() {
            stmt.extend(token.sequence.to_le_bytes());
            stmt.extend(token.position.to_le_bytes());
            stmt.extend(token.id.to_le_bytes());
            stmt.push(u8::from(*end || i + 1 == self.len()));
            for l in &self.layers[i * LAYERS..][..LAYERS] {
                stmt.extend(l.input.iter().map(|&x| x as u8));
                stmt.extend(l.winners);
                for x in &l.output {
                    stmt.extend(x.to_le_bytes());
                }
            }
        }
        Ok(stmt)
    }

    pub fn seal(
        &self,
        bank: &dyn Matrices,
        profile: TerminalProfile,
    ) -> Result<CoInferenceReceipt> {
        self.seal_with_engine(bank, profile, None)
    }

    pub fn seal_with_engine(
        &self,
        bank: &dyn Matrices,
        profile: TerminalProfile,
        engine: Option<&dyn spliff_prover::FusedTableEngine>,
    ) -> Result<CoInferenceReceipt> {
        if !supported(profile) {
            return Err("unsupported Qwen terminal profile".into());
        }
        check_receipt_layout(self.len())?;
        let statement = self.statement()?;
        let plan = Plan::parse(&statement)?;
        let vk = plan.key();
        let ports = projection::Ports::new(&plan, bank);
        let receipt_bytes = plan.prove(&vk, &ports, self, &statement, profile, engine)?;
        if !check(&vk, &ports, &statement, &receipt_bytes, profile) {
            return Err("Qwen standalone verification failed".into());
        }
        Ok(CoInferenceReceipt {
            statement,
            receipt_bytes,
        })
    }

    /// Re-evaluate a stream of public block boundaries and check its claimed results.
    pub fn from_statement(bank: &dyn Matrices, stmt: &[u8]) -> Result<Self> {
        let plan = Plan::parse(stmt)?;
        let mut out = Self::default();
        for (t, &(token, pause)) in plan.tokens.iter().enumerate() {
            for l in 0..LAYERS {
                let b = &plan.blocks[t * LAYERS + l];
                let trace = LayerTrace::execute(bank, l, &b.input)?;
                if trace.winners != b.winners || trace.output != b.output {
                    return Err("Qwen block boundary mismatch".into());
                }
                out.push_layer(l, trace)?;
            }
            out.commit(token)?;
            if pause {
                out.pause()?;
            }
        }
        Ok(out)
    }

    /// Input stream of (sequence u64, position u64, token u32, pause u8)
    /// followed by 40 consecutive q8 input vectors per token, little endian.
    pub fn read(bank: &dyn Matrices, mut reader: impl Read) -> Result<Self> {
        let mut out = Self::default();
        let mut h = [0; TOKEN_HEADER];
        while reader.read(&mut h[..1])? != 0 {
            reader.read_exact(&mut h[1..])?;
            let (token, pause) = header(&h)?;
            for layer in 0..LAYERS {
                let mut x = [0; HIDDEN];
                reader.read_exact(&mut x)?;
                out.push_layer(
                    layer,
                    LayerTrace::execute(bank, layer, &x.map(|v| v as i8))?,
                )?;
            }
            out.commit(token)?;
            if pause {
                out.pause()?;
            }
        }
        if out.is_empty() {
            return Err("empty Qwen stream".into());
        }
        Ok(out)
    }
}

fn valid_token(prev: Option<&(Token, bool)>, token: Token) -> bool {
    token.id < VOCAB
        && prev.is_none_or(|(p, end)| {
            *end || (p.sequence == token.sequence
                && p.position.checked_add(1) == Some(token.position))
        })
}

fn header(h: &[u8]) -> Result<(Token, bool)> {
    if h[TOKEN_HEADER - 1] > 1 {
        return Err("invalid pause marker".into());
    }
    Ok((
        Token {
            sequence: u64::from_le_bytes(h[..8].try_into()?),
            position: u64::from_le_bytes(h[8..16].try_into()?),
            id: u32::from_le_bytes(h[16..20].try_into()?),
        },
        h[TOKEN_HEADER - 1] != 0,
    ))
}
struct Boundary {
    input: Vec<i8>,
    winners: [u8; TOP],
    output: Vec<i32>,
}
struct Plan {
    tokens: Vec<(Token, bool)>,
    blocks: Vec<Boundary>,
    buckets: Vec<Buckets>,
}
impl Plan {
    fn parse(stmt: &[u8]) -> Result<Self> {
        if stmt.len() > MAX_STATEMENT
            || stmt.len() <= 40
            || !stmt.starts_with(MAGIC)
            || stmt[8..40] != model_digest()
            || !(stmt.len() - 40).is_multiple_of(RECORD)
        {
            return Err("invalid Qwen statement".into());
        }
        check_receipt_layout((stmt.len() - 40) / RECORD)?;
        let mut tokens = vec![];
        let mut blocks = vec![];
        for record in stmt[40..].chunks_exact(RECORD) {
            let (token, end) = header(record)?;
            if !valid_token(tokens.last(), token) {
                return Err("invalid token log".into());
            }
            tokens.push((token, end));
            for b in record[TOKEN_HEADER..].chunks_exact(5 * HIDDEN + TOP) {
                let input = b[..HIDDEN].iter().map(|&x| x as i8).collect();
                let winners = b[HIDDEN..HIDDEN + TOP].try_into()?;
                let output = b[HIDDEN + TOP..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&x| i32::from_le_bytes(x))
                    .collect();
                blocks.push(Boundary {
                    input,
                    winners,
                    output,
                });
            }
        }
        if !tokens.last().unwrap().1 {
            return Err("unsealed Qwen epoch".into());
        }
        let buckets = (0..LAYERS)
            .map(|l| {
                Buckets::from_winners(
                    blocks[l..]
                        .iter()
                        .step_by(LAYERS)
                        .map(|b| b.winners)
                        .collect(),
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            tokens,
            blocks,
            buckets,
        })
    }
    fn rows(&self) -> Vec<usize> {
        vec![self.blocks.len(), self.blocks.len() * CALLS]
    }
}

fn check(
    vk: &spliff_verify::VerifierKey,
    ports: &projection::Ports<'_>,
    statement: &[u8],
    proof: &[u8],
    profile: TerminalProfile,
) -> bool {
    proof.len() <= MAX_RECEIPT
        && supported(profile)
        && spliff_verify::folded::verify_projected(
            vk,
            statement,
            proof,
            profile,
            ports.plan.rows(),
            ports,
        )
        .is_some()
}

/// No inference, witness, replay digest, or prover-supplied projected key.
pub fn verify(
    bank: &dyn Matrices,
    statement: &[u8],
    proof: &[u8],
    profile: TerminalProfile,
) -> bool {
    if proof.len() > MAX_RECEIPT
        || !supported(profile)
        || SpliffProof::profile_from_bytes(proof) != Some(profile)
    {
        return false;
    }
    let Ok(plan) = Plan::parse(statement) else {
        return false;
    };
    check(
        &plan.key(),
        &projection::Ports::new(&plan, bank),
        statement,
        proof,
        profile,
    )
}

pub fn audit(
    bank: &dyn Matrices,
    statement: &[u8],
    proof: &[u8],
    profile: TerminalProfile,
) -> Result<()> {
    let plan = Plan::parse(statement)?;
    let vk = plan.key();
    let ports = projection::Ports::new(&plan, bank);
    let verify = |p: &[u8]| check(&vk, &ports, statement, p, profile);
    if !verify(proof) {
        return Err("invalid Qwen proof".into());
    }
    let p = SpliffProof::from_bytes(proof).ok_or("invalid SPLF60")?;
    if p.needs_replay() || !vk.masks_transcript(proof) {
        return Err("unmasked receipt".into());
    }
    let mut bytes = proof.to_vec();
    for i in 0..25 {
        let pos = i * (bytes.len() - 1) / 24;
        bytes[pos] ^= 1 << (i % 8);
        if verify(&bytes) {
            return Err(format!("accepted mutation {i}").into());
        }
        bytes[pos] = proof[pos];
    }
    if !verify(&bytes) {
        return Err("restored receipt rejected".into());
    }
    Ok(())
}
