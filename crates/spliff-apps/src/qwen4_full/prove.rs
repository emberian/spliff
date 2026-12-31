//! Streaming Qwen4 receipts. The application statement contains exactly one
//! model root and two length-delimited token strings. Commitments and proof
//! framing live in the receipt.
use super::{circuit::segment_statement, FullQwen4IntModel, FullTrace, VOCAB};
use crate::Result;
use spliff_core::{
    field::{P60, PM60_D, PM60_RANK},
    TerminalProfile,
};
use spliff_prover::FusedTableEngine;
use zeroize::Zeroizing;

const STATEMENT_LIMIT: usize = 1024;
const MAX_IDS: usize = (STATEMENT_LIMIT - 1 - 32 - 8) / 4;

pub fn statement(root: [u8; 32], prompt: &[u32], generated: &[u32]) -> Result<Vec<u8>> {
    let ids = prompt.len().saturating_add(generated.len());
    if ids > MAX_IDS {
        return Err(format!(
            "Qwen4 statement needs {} bytes for {ids} IDs, limit is {MAX_IDS} prompt and output IDs combined",
            ids.saturating_mul(4).saturating_add(40)
        ).into());
    }
    if prompt.is_empty()
        || generated.is_empty()
        || prompt
            .iter()
            .chain(generated)
            .any(|&id| id as usize >= VOCAB)
    {
        return Err("invalid Qwen4 token strings".into());
    }
    let mut out = root.to_vec();
    for ids in [prompt, generated] {
        out.extend((ids.len() as u32).to_le_bytes());
        for id in ids {
            out.extend(id.to_le_bytes());
        }
    }
    Ok(out)
}

fn take<'a>(data: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (item, rest) = data.split_at_checked(n)?;
    *data = rest;
    Some(item)
}
fn size(data: &mut &[u8]) -> Option<usize> {
    Some(u32::from_le_bytes(take(data, 4)?.try_into().ok()?) as usize)
}

pub fn tokens(root: [u8; 32], stmt: &[u8]) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut data = stmt;
    if stmt.len() >= STATEMENT_LIMIT || take(&mut data, 32)? != root {
        return None;
    }
    let mut read = || {
        let n = size(&mut data)?;
        let bytes = take(&mut data, n.checked_mul(4)?)?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>(),
        )
    };
    let (prompt, generated) = (read()?, read()?);
    (statement(root, &prompt, &generated).ok()? == stmt).then_some((prompt, generated))
}

pub(super) const MASK: usize = 144 * PM60_D;
pub(super) const IMAGE: usize = PM60_RANK * PM60_D;
pub(super) struct Boundary {
    pub image: Vec<u64>,
    pub mask: Zeroizing<Vec<i64>>,
}
impl Boundary {
    pub(super) fn fresh() -> Result<Self> {
        let mut entropy = Zeroizing::new(vec![0u8; MASK * 2]);
        getrandom::fill(&mut entropy).map_err(|_| "Qwen4 boundary entropy")?;
        let mask = entropy
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| i64::from(u16::from_le_bytes(v) & 4095) - 2048)
            .collect();
        Ok(Self {
            image: vec![],
            mask: Zeroizing::new(mask),
        })
    }
    fn read(data: &mut &[u8]) -> Option<Self> {
        let image = take(data, IMAGE * 8)?
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect::<Vec<_>>();
        if image.iter().any(|&v| v >= P60) {
            return None;
        }
        Some(Self {
            image,
            mask: Zeroizing::new(vec![0; MASK]),
        })
    }
    fn write(&self, out: &mut Vec<u8>) {
        for x in &self.image {
            out.extend(x.to_le_bytes());
        }
    }
}

use super::{
    circuit::{Setup, Templates},
    FullQwen4Catalog, LAYERS, MODEL_ROOT,
};
use spliff_core::SpliffProof;

fn supported(p: TerminalProfile) -> bool {
    matches!(
        p,
        TerminalProfile::CompactZk
            | TerminalProfile::ZeroAbortZk
            | TerminalProfile::StatisticalLhlZk
    )
}

fn initial(stmt: &[u8]) -> [u8; 32] {
    blake3::derive_key("spliff/qwen4/full-chain/v1", stmt)
}
fn context(prefix: &[u8; 32], i: usize, metadata: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(prefix);
    h.update(&(i as u32).to_le_bytes()).update(metadata);
    h.finalize().into()
}

fn head(i: usize, prompt: usize, generated: &[u32]) -> Option<(usize, usize)> {
    (i >= LAYERS).then(|| (prompt - 1 + i - LAYERS, generated[i - LAYERS] as usize))
}

pub fn prove(
    model: &FullQwen4IntModel,
    prompt: &[u32],
    generated: &[u32],
    profile: TerminalProfile,
    engine: Option<&dyn FusedTableEngine>,
) -> Result<Vec<u8>> {
    run(model, None, prompt, generated, profile, engine, false)
}

/// Consume an accelerator's raw dot products. Their inputs and order are
/// checked against the graph. Only authenticated GGUF pages supply weights
/// and shifts, and all dot products still enter the masked matrix opening.
pub fn prove_trace(
    model: &FullQwen4IntModel,
    trace: &FullTrace,
    prompt: &[u32],
    generated: &[u32],
    profile: TerminalProfile,
    engine: Option<&dyn FusedTableEngine>,
) -> Result<Vec<u8>> {
    run(
        model,
        Some(trace),
        prompt,
        generated,
        profile,
        engine,
        false,
    )
}

/// Execute and range-check one layer at a time, without producing a receipt.
pub fn check_witness(model: &FullQwen4IntModel, prompt: &[u32], generated: &[u32]) -> Result<()> {
    run(
        model,
        None,
        prompt,
        generated,
        TerminalProfile::CompactZk,
        None,
        true,
    )
    .map(|_| ())
}

/// Check graph and range compatibility of an accelerated execution before
/// committing. This diagnostic does not verify the raw matrix products.
pub fn check_trace(
    model: &FullQwen4IntModel,
    trace: &FullTrace,
    prompt: &[u32],
    generated: &[u32],
) -> Result<()> {
    run(
        model,
        Some(trace),
        prompt,
        generated,
        TerminalProfile::CompactZk,
        None,
        true,
    )
    .map(|_| ())
}

fn run(
    model: &FullQwen4IntModel,
    trace: Option<&FullTrace>,
    prompt: &[u32],
    generated: &[u32],
    profile: TerminalProfile,
    engine: Option<&dyn FusedTableEngine>,
    inspect: bool,
) -> Result<Vec<u8>> {
    if !supported(profile) || model.root() != MODEL_ROOT {
        return Err("unsupported Qwen4 model or proof profile".into());
    }
    let stmt = statement(model.root(), prompt, generated)?;
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(&generated[..generated.len() - 1]);
    if let Some(t) = trace {
        if t.model_root != model.root()
            || t.tokens.len() != ids.len()
            || t.tokens.iter().zip(&ids).enumerate().any(|(i, (t, &id))| {
                t.position != i || t.token_id != id || t.layers.len() != LAYERS
            })
            || t.tokens[prompt.len() - 1..]
                .iter()
                .zip(generated)
                .any(|(t, &id)| t.head.next_token_id != id)
        {
            return Err("wrong model or causal trace".into());
        }
    }
    let mut receipt = vec![];
    let mut prefix = initial(&stmt);
    let mut left = None;
    let mut templates = Templates::default();
    let mut values = Zeroizing::new(vec![]);
    for i in 0..LAYERS + generated.len() {
        let mut right = (i < LAYERS).then(Boundary::fresh).transpose()?;
        let setup = Setup {
            model: Some(model),
            catalog: model.catalog(),
            fetch: &|name, page| model.load(name, page),
            engine,
            trace,
            tokens: &ids,
            layer: i,
            head: head(i, prompt.len(), generated),
        };
        let s = setup.compile(
            Some(&values),
            left.as_mut(),
            right.as_mut(),
            None,
            &mut templates,
        )?;
        if inspect || std::env::var_os("SPLIFF_QWEN_LOG").is_some() {
            s.log_geometry(i);
        }
        if !inspect {
            let first = receipt.len();
            if let Some(e) = &right {
                e.write(&mut receipt);
            }
            receipt.extend(&s.route);
            let ctx = context(&prefix, i, &receipt[first..]);
            let proof = s.prove(&segment_statement(&ctx), profile)?;
            prefix = blake3::keyed_hash(&ctx, &proof).into();
            receipt.extend(u32::try_from(proof.len())?.to_le_bytes());
            receipt.extend(proof);
        }
        if i < LAYERS {
            left = right;
            values = s.output;
        }
    }
    Ok(receipt)
}

pub fn verify(
    model: &FullQwen4IntModel,
    stmt: &[u8],
    receipt: &[u8],
    profile: TerminalProfile,
) -> bool {
    verify_pages(
        model.catalog(),
        &|s, p| model.load(s, p),
        stmt,
        receipt,
        profile,
    )
}

/// The host supplies only raw public GGUF pages. The catalog authenticates
/// every page before decoding. Neither the integer evaluator nor a trace is
/// needed by the verifier.
pub fn verify_pages(
    catalog: &FullQwen4Catalog,
    fetch: &dyn Fn(&str, usize) -> Result<Vec<u8>>,
    stmt: &[u8],
    receipt: &[u8],
    profile: TerminalProfile,
) -> bool {
    verify_inner(catalog, fetch, stmt, receipt, profile).is_some()
}

type Frame<'a> = (&'a [u8], [u8; 32], &'a [u8]);
fn frames<'a>(
    stmt: &[u8],
    mut receipt: &'a [u8],
    profile: TerminalProfile,
    positions: usize,
    count: usize,
) -> Option<(Vec<Frame<'a>>, Vec<Boundary>)> {
    let mut prefix = initial(stmt);
    let mut frames = vec![];
    let mut edges = vec![];
    // Reject malformed framing, profile changes and broken transcript
    // chains before requesting a single model page.
    for i in 0..count {
        let start = receipt;
        let route = if i < LAYERS {
            edges.push(Boundary::read(&mut receipt)?);
            take(&mut receipt, positions * 8)?
        } else {
            &[]
        };
        let ctx = context(&prefix, i, &start[..start.len() - receipt.len()]);
        let len = size(&mut receipt)?;
        if len > 16 << 20 {
            return None;
        }
        let bytes = take(&mut receipt, len)?;
        let proof = SpliffProof::from_bytes(bytes)?;
        if proof.profile != profile
            || proof.needs_replay()
            || proof.columns != 3
            || proof.statement_digest != *blake3::hash(&segment_statement(&ctx)).as_bytes()
        {
            return None;
        }
        prefix = blake3::keyed_hash(&ctx, bytes).into();
        frames.push((route, ctx, bytes));
    }
    if !receipt.is_empty() {
        return None;
    }
    Some((frames, edges))
}

fn verify_inner(
    catalog: &FullQwen4Catalog,
    fetch: &dyn Fn(&str, usize) -> Result<Vec<u8>>,
    stmt: &[u8],
    receipt: &[u8],
    profile: TerminalProfile,
) -> Option<()> {
    if !supported(profile) || catalog.root() != MODEL_ROOT {
        return None;
    }
    let (prompt, generated) = tokens(catalog.root(), stmt)?;
    let mut ids = prompt.clone();
    ids.extend_from_slice(&generated[..generated.len() - 1]);
    let (frames, mut edges) = frames(stmt, receipt, profile, ids.len(), LAYERS + generated.len())?;
    let mut templates = Templates::default();
    for (i, (route, ctx, proof)) in frames.into_iter().enumerate().rev() {
        let setup = Setup {
            model: None,
            catalog,
            fetch,
            engine: None,
            trace: None,
            tokens: &ids,
            layer: i,
            head: head(i, prompt.len(), &generated),
        };
        let (left, right) = edges.split_at_mut(i.min(LAYERS));
        let s = setup
            .compile(
                None,
                left.last_mut(),
                right.first_mut(),
                Some(route),
                &mut templates,
            )
            .ok()?;
        if !s.verify(&segment_statement(&ctx), proof, profile) {
            return None;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_framing() {
        let root = [42; 32];
        let s = statement(root, &[9419, 1814], &[0]).unwrap();
        assert_eq!(s.len(), 52);
        assert_eq!(tokens(root, &s), Some((vec![9419, 1814], vec![0])));
        assert!(tokens([0; 32], &s).is_none());
        for n in 0..s.len() {
            assert!(tokens(root, &s[..n]).is_none());
        }
        assert!(statement(root, &[1; 244], &[0]).unwrap().len() < 1024);
        assert!(statement(root, &[1; 245], &[0]).is_err());
        assert!(statement(root, &[1], &[VOCAB as u32]).is_err());
        assert!(statement(root, &[], &[0]).is_err());
        assert!(statement(root, &[0], &[]).is_err());
    }

    #[test]
    #[ignore = "requires a one- or two-token GGUF receipt and the public model"]
    fn real_port_mutations() -> Result<()> {
        use std::{fs, path::PathBuf};
        let path = PathBuf::from(std::env::var("QWEN_PACKET")?);
        let model = FullQwen4IntModel::open(&PathBuf::from(std::env::var("QWEN_GGUF")?))?;
        let profile = TerminalProfile::CompactZk;
        let stmt = fs::read(path.join("statement"))?;
        let bytes = fs::read(path.join("proof"))?;
        let (ids, out) = tokens(model.root(), &stmt).ok_or("invalid statement")?;
        assert!(matches!(ids.len(), 1 | 2) && out.len() == 1);
        let (parsed, mut edges) =
            frames(&stmt, &bytes, profile, ids.len(), LAYERS + 1).ok_or("invalid frames")?;
        let mut templates = Templates::default();
        for (i, names) in [
            (
                0,
                &[
                    "GDN recurrence",
                    "convolution",
                    "inverse RMS",
                    "HC mixed",
                    "expert product",
                    "down quotient",
                    "down remainder",
                    "down complement",
                    "expert mixture",
                ][..],
            ),
            (3, &["attention score", "RoPE output", "softmax weight"][..]),
            (LAYERS, &["winning logit"][..]),
        ] {
            let (route, ctx, proof) = parsed[i];
            let setup = Setup {
                model: None,
                catalog: model.catalog(),
                fetch: &|name, page| model.load(name, page),
                engine: None,
                trace: None,
                tokens: &ids,
                layer: i,
                head: head(i, ids.len(), &out),
            };
            let (left, right) = edges.split_at_mut(i);
            let s = setup.compile(
                None,
                left.last_mut(),
                right.first_mut(),
                Some(route),
                &mut templates,
            )?;
            s.check_offsets(&segment_statement(&ctx), proof, profile, names);
            if i == 0 {
                let changed = |name: &str, page| {
                    let mut b = model.page(name, page)?;
                    if name == "blk.0.ssm_conv1d.weight" {
                        b[0] ^= 1;
                    }
                    Ok(b)
                };
                let invalid = Setup {
                    fetch: &changed,
                    ..setup
                };
                let error = invalid
                    .compile(None, None, right.first_mut(), Some(route), &mut templates)
                    .err()
                    .ok_or("accepted changed taps")?;
                assert!(error.to_string().contains("ssm_conv1d"));
                eprintln!("rejected modified convolution tap page");
            }
        }
        Ok(())
    }
}
