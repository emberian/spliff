//! Prompt-driven execution shared by the CLI and the inference worker.
use super::{prove, FullBackend, FullQwen4IntModel, FullTrace, CONTEXT, VOCAB};
use crate::{co_inference::CoInferenceReceipt, Result};
use spliff_core::TerminalProfile;
use spliff_prover::FusedTableEngine;
use std::time::{Duration, Instant};

pub fn parse_prompt(ids: &str) -> Result<Vec<u32>> {
    ids.split(',')
        .map(|s| {
            let id = s
                .trim()
                .parse::<u32>()
                .map_err(|_| "expected comma-separated token IDs")?;
            if id as usize >= VOCAB {
                return Err("token outside Qwen4 vocabulary".into());
            }
            Ok(id)
        })
        .collect()
}

pub struct Generation {
    pub trace: FullTrace,
    pub generated: Vec<u32>,
}

pub fn generate(
    model: &FullQwen4IntModel,
    prompt: &[u32],
    steps: usize,
    backend: &mut dyn FullBackend,
) -> Result<Generation> {
    if prompt.is_empty()
        || steps == 0
        || prompt.iter().any(|&x| x as usize >= VOCAB)
        || prompt.len().saturating_add(steps - 1) > CONTEXT
    {
        return Err("invalid Qwen4 prompt or rollout length".into());
    }
    let trace = model.generate_with(prompt, steps, backend)?;
    if trace.model_root != model.root()
        || trace.tokens.len() != prompt.len() + steps - 1
        || trace
            .tokens
            .iter()
            .zip(prompt)
            .any(|(t, &id)| t.token_id != id)
        || trace.tokens[prompt.len() - 1..]
            .windows(2)
            .any(|t| t[0].head.next_token_id != t[1].token_id)
    {
        return Err("inconsistent Qwen4 causal trace".into());
    }
    let generated = trace.tokens[prompt.len() - 1..]
        .iter()
        .map(|t| t.head.next_token_id)
        .collect();
    Ok(Generation { trace, generated })
}

pub fn seal(
    model: &FullQwen4IntModel,
    prompt: &[u32],
    run: &Generation,
    profile: TerminalProfile,
    engine: Option<&dyn FusedTableEngine>,
) -> Result<CoInferenceReceipt> {
    let statement = prove::statement(model.root(), prompt, &run.generated)?;
    let receipt_bytes =
        prove::prove_trace(model, &run.trace, prompt, &run.generated, profile, engine)?;
    Ok(CoInferenceReceipt {
        statement,
        receipt_bytes,
    })
}

pub fn check(
    model: &FullQwen4IntModel,
    receipt: &CoInferenceReceipt,
    profile: TerminalProfile,
    tamper: bool,
) -> Result<Duration> {
    let verify = |bytes: &[u8]| prove::verify(model, &receipt.statement, bytes, profile);
    let start = Instant::now();
    if !verify(&receipt.receipt_bytes) {
        return Err("Qwen4 full-graph receipt rejected".into());
    }
    let elapsed = start.elapsed();
    if tamper {
        check_mutations(&receipt.receipt_bytes, verify)?;
    }
    Ok(elapsed)
}

fn check_mutations(bytes: &[u8], mut verify: impl FnMut(&[u8]) -> bool) -> Result<()> {
    if bytes.len() < 25 {
        return Err("receipt too short for 25 distinct mutations".into());
    }
    let mut changed = bytes.to_owned();
    for i in 0..25 {
        let offset = ((bytes.len() - 1) as u128 * i / 24) as usize;
        changed[offset] ^= 1 << (i % 8);
        if verify(&changed) {
            return Err(format!("accepted mutated receipt at byte {offset}").into());
        }
        changed[offset] = bytes[offset];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_ids_and_mutation_coverage() {
        assert_eq!(parse_prompt("0, 248319").unwrap(), [0, 248319]);
        for s in ["", "-1", "1,", "1,,3", "248320", "1.0"] {
            assert!(parse_prompt(s).is_err());
        }
        let mut seen = std::collections::BTreeSet::new();
        let data = [0; 997];
        check_mutations(&data, |x| {
            assert_eq!(x.iter().map(|v| v.count_ones()).sum::<u32>(), 1);
            assert!(seen.insert(x.iter().position(|&v| v != 0).unwrap()));
            false
        })
        .unwrap();
        assert_eq!(seen.len(), 25);
        assert!(check_mutations(&data, |x| x[996] != 0).is_err());
    }
}
