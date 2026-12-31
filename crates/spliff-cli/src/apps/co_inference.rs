use super::*;
use spliff_apps::co_inference::{
    verify_co_inference, Checkpoint, CoInferenceSession, EpochSummary, ModelCommitment,
    PrecommittedWeightBank, TokenTraceStep, EPOCH_SIZE, MAX_RECEIPT, MAX_TOKENS, VOCAB,
};

fn rss_mib() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string("/proc/self/status").ok()?;
        let line = stat.lines().find_map(|l| l.strip_prefix("VmRSS:"))?;
        Some(line.split_whitespace().next()?.parse::<f64>().ok()? / 1024.)
    }
    #[cfg(target_os = "macos")]
    {
        let ps = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        Some(
            std::str::from_utf8(&ps.stdout)
                .ok()?
                .trim()
                .parse::<f64>()
                .ok()?
                / 1024.,
        )
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    None
}

fn show_epoch(e: &EpochSummary) {
    let rss = rss_mib().map_or(String::new(), |r| format!("  process RSS {r:.2} MiB"));
    println!(
        "  epoch {:>3}  {:>4} tokens  fold {:.3} ms  active buffer {:.3} MiB{rss}",
        e.index + 1,
        e.tokens,
        e.elapsed.as_secs_f64() * 1e3,
        e.buffer_bytes as f64 / 1048576.
    );
}

fn check(
    key: &ModelCommitment,
    stmt: &[u8],
    proof: &[u8],
    profile: TerminalProfile,
    tamper: bool,
) -> Result<()> {
    let verify = |bytes: &[u8]| verify_co_inference(key, stmt, bytes, profile);
    if !verify(proof) {
        return Err("standalone verification failed".into());
    }
    let mut samples = [Duration::ZERO; 5];
    for t in &mut samples {
        let start = Instant::now();
        if !verify(proof) {
            return Err("receipt rejected".into());
        }
        *t = start.elapsed();
    }
    samples.sort_unstable();
    let p = SpliffProof::from_bytes(proof).ok_or("noncanonical receipt")?;
    // Header classification is independent of the relation. The pinned
    // model and ordered statement were verified above.
    let header = VerifierKey::from_srel(spliff_core::SrelBundle {
        name: "header".into(),
        tables: vec![],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    });
    let masked = header.masks_transcript(proof);
    if !masked || p.needs_replay() {
        return Err("expected a masked standalone co-inference receipt".into());
    }
    println!(
        "  {}  {} bytes ({:.2} KiB)  standalone verify {:.3} ms (1 core, warm median)  ✓",
        profile_name(profile),
        proof.len(),
        proof.len() as f64 / 1024.,
        samples[2].as_secs_f64() * 1e3
    );
    println!(
        "  SPLF60 direct  needs_replay={}  masks_transcript={}  public log {} bytes",
        p.needs_replay(),
        masked,
        stmt.len()
    );
    if tamper {
        let mut bytes = proof.to_vec();
        for i in 0..25 {
            let off = i * (proof.len() - 1) / 24;
            bytes[off] ^= 1 << (i % 8);
            if verify(&bytes) {
                return Err(format!("accepted mutated receipt at byte {off}").into());
            }
            bytes[off] = proof[off];
        }
        println!("  rejected 25/25 single-bit mutations");
    }
    Ok(())
}

// The inference loop can get at most one epoch ahead of the sidecar.
// Waiting for a full queue is real in-band latency and is timed separately.
fn stream(
    bank: &Checkpoint,
    session: &mut CoInferenceSession,
    tokens: usize,
    turns: usize,
) -> Result<()> {
    use std::sync::mpsc::{sync_channel, TrySendError};
    let (tx, rx) = sync_channel::<(TokenTraceStep, bool)>(EPOCH_SIZE);
    let (mut enqueue, mut wait) = (Duration::ZERO, Duration::ZERO);
    let (push, folds, epochs) = std::thread::scope(|scope| -> Result<_> {
        let worker = scope.spawn(move || -> Result<_> {
            let mut push = Duration::ZERO;
            let mut folds = Duration::ZERO;
            let mut epochs = 0;
            for (step, pause) in rx {
                let before = session.sealed_tokens();
                let start = Instant::now();
                session.push_token(step)?;
                push += start.elapsed();
                let summary = if session.sealed_tokens() != before {
                    let e = session.last_epoch().ok_or("missing automatic fold")?;
                    push = push.saturating_sub(e.elapsed);
                    e.clone()
                } else if pause {
                    session.flush_epoch()?
                } else {
                    continue;
                };
                folds += summary.elapsed;
                epochs += 1;
                show_epoch(&summary);
            }
            if session.sealed_tokens() != tokens {
                return Err("incomplete co-inference stream".into());
            }
            Ok((push, folds, epochs))
        });
        'turns: for turn in 0..turns {
            let end = (turn + 1) * tokens / turns;
            let mut input_id = (turn % VOCAB) as u8;
            for t in turn * tokens / turns..end {
                let step = bank.step(input_id)?;
                input_id = step.output_id;
                let start = Instant::now();
                match tx.try_send((step, t + 1 == end)) {
                    Ok(()) => {}
                    Err(TrySendError::Full(item)) => {
                        let stalled = Instant::now();
                        if tx.send(item).is_err() {
                            break 'turns;
                        }
                        wait += stalled.elapsed();
                    }
                    Err(TrySendError::Disconnected(_)) => break 'turns,
                }
                enqueue += start.elapsed();
            }
        }
        drop(tx);
        worker.join().map_err(|_| "co-inference worker panicked")?
    })?;
    let us = |d: Duration| d.as_secs_f64() * 1e6 / tokens as f64;
    println!(
        "  in-band {:.3} µs/tok (includes {:.3} µs/tok queue wait)  sidecar push {:.3} µs/tok  background fold {:.3} ms/epoch",
        us(enqueue), us(wait), us(push), folds.as_secs_f64() * 1e3 / epochs as f64
    );
    Ok(())
}

fn read_public(path: PathBuf, limit: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut buf = Vec::new();
    File::open(&path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut buf)?;
    if buf.len() > limit {
        return Err(format!("oversized co-inference file {}", path.display()).into());
    }
    Ok(buf)
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut tokens = None;
    let mut turns = None;
    let mut engine = None;
    let (mut out, mut input, mut model_pub, mut statement, mut verify) =
        (None, None, None, None, None);
    let mut profile = TerminalProfile::CompactZk;
    let mut tamper = false;
    let mut fixture = false;
    let mut trace = None;
    let mut seen = std::collections::HashSet::new();
    while let Some(flag) = args.next() {
        if !seen.insert(flag.clone()) {
            return Err(format!("repeated option {flag}").into());
        }
        let mut val = || option_value(&mut args, &flag);
        match flag.as_str() {
            "--tokens" => tokens = Some(val()?.parse::<usize>()?),
            "--engine" => engine = Some(val()?),
            "--turns" => turns = Some(val()?.parse::<usize>()?),
            "--input" => input = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--model-pub" => model_pub = Some(PathBuf::from(val()?)),
            "--statement" => statement = Some(PathBuf::from(val()?)),
            "--verify" => verify = Some(PathBuf::from(val()?)),
            "--profile" => profile = parse_profile(&val()?)?,
            "--tamper" => tamper = true,
            "--fixture" => fixture = true,
            "--trace" => trace = Some(PathBuf::from(val()?)),
            _ => return Err(format!("unexpected co-infer option {flag}").into()),
        }
    }
    if !fixture {
        use spliff_apps::{
            co_inference::qwen4,
            unsloth_gguf::{co_inference_inputs, IntegerBank},
        };
        if tokens.is_some() || turns.is_some() || (verify.is_some() && engine.is_some()) {
            return Err("Qwen requires --trace or --verify and --input. Use --fixture for the small regression demo.".into());
        }
        let input = input.ok_or("missing --input Qwen GGUF directory")?;
        let bank = IntegerBank::open(&input)?;
        let start = Instant::now();
        let (stmt, proof, outputs) = if let Some(path) = verify {
            if trace.is_some() || out.is_some() {
                return Err("--verify conflicts with --trace and --out".into());
            }
            if let Some(path) = model_pub {
                if read_public(path, qwen4::model_key().len())? != qwen4::model_key() {
                    return Err("incorrect Qwen integer catalog".into());
                }
            }
            let stmt = read_public(
                statement.ok_or("missing --statement")?,
                qwen4::MAX_STATEMENT,
            )?;
            let proof = read_public(path, qwen4::MAX_RECEIPT)?;
            if !tamper {
                let start_verify = Instant::now();
                if !qwen4::verify(&bank, &stmt, &proof, profile) {
                    return Err("Qwen standalone verification failed".into());
                }
                println!(
                    "  standalone verify {:.3} ms",
                    start_verify.elapsed().as_secs_f64() * 1e3
                );
            }
            (stmt, proof, None)
        } else {
            let trace = trace.ok_or("missing --trace FILE with 40 q8 layer inputs per token")?;
            let outputs = Outputs::open(model_pub, statement, out)?;
            outputs.protect_inputs(
                &co_inference_inputs(&input)?
                    .each_ref()
                    .map(|p| Some(p.as_path())),
            )?;
            outputs.protect_inputs(&[Some(trace.as_path())])?;
            let file = File::open(trace)?;
            let meta = file.metadata()?;
            if meta.is_file() {
                let bytes = usize::try_from(meta.len())?;
                if !bytes.is_multiple_of(qwen4::TRACE_RECORD) {
                    return Err("incomplete Qwen trace record".into());
                }
                qwen4::check_receipt_layout(bytes / qwen4::TRACE_RECORD)?;
            }
            let session = qwen4::Session::read(&bank, std::io::BufReader::new(file))?;
            println!("Qwen4-35B-A3B integer MoE, {} tokens, 40 layers, 2048 -> 512, top 8 of 256 + shared", session.len());
            let fleet = engine.as_deref().map(Fleet::open).transpose()?;
            let start_seal = Instant::now();
            let receipt =
                session.seal_with_engine(&bank, profile, fleet.as_ref().map(Fleet::backend))?;
            println!(
                "  seal with self-verification {:.3} ms",
                start_seal.elapsed().as_secs_f64() * 1e3
            );
            (receipt.statement, receipt.receipt_bytes, Some(outputs))
        };
        if tamper {
            qwen4::audit(&bank, &stmt, &proof, profile)?;
            println!("rejected 25/25 single-bit mutations");
        }
        let receipt = SpliffProof::from_bytes(&proof).ok_or("noncanonical Qwen proof")?;
        println!(
            "Qwen SPLF60 folded {} bytes, public boundaries {} bytes, needs_replay={}, masked, {:.3}s total",
            proof.len(), stmt.len(), receipt.needs_replay(), start.elapsed().as_secs_f64()
        );
        println!("  model {}", blake3::Hash::from(qwen4::model_digest()));
        if let Some(mut files) = outputs {
            files.prepare(&stmt, || Ok(qwen4::model_key().to_vec()))?;
            files.publish(&proof)?;
        }
        return Ok(());
    }
    if trace.is_some() {
        return Err("--trace conflicts with --fixture".into());
    }
    // Use a single Rayon worker for every timed verification, including
    // the PM60 terminal matrix multiplication.
    #[cfg(not(target_family = "wasm"))]
    let cpu = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let verify_fixture = |vk: &ModelCommitment, stmt: &[u8], bytes: &[u8]| {
        let run = || check(vk, stmt, bytes, profile, tamper);
        #[cfg(not(target_family = "wasm"))]
        return cpu.install(run);
        #[cfg(target_family = "wasm")]
        run()
    };
    if let Some(path) = verify {
        if input.is_some()
            || out.is_some()
            || tokens.is_some()
            || turns.is_some()
            || engine.is_some()
        {
            return Err(
                "--verify only accepts --model-pub, --statement, --profile and --tamper".into(),
            );
        }
        let vk = ModelCommitment::from_bytes(&read_public(
            model_pub.ok_or("missing --model-pub")?,
            2 << 20,
        )?)?;
        let stmt = read_public(statement.ok_or("missing --statement")?, 40 + 3 * MAX_TOKENS)?;
        let bytes = read_public(path, MAX_RECEIPT - 1)?;
        return verify_fixture(&vk, &stmt, &bytes);
    }
    let tokens = tokens.unwrap_or(64);
    let turns = turns.unwrap_or(1);
    if !(1..=MAX_TOKENS).contains(&tokens) || !(1..=tokens).contains(&turns) {
        return Err(format!("expected 1..={MAX_TOKENS} tokens and 1..=tokens turns").into());
    }
    let mut outputs = Outputs::open(model_pub, statement, out)?;
    let start = Instant::now();
    let (bank, name) = if let Some(path) = input {
        let inputs = spliff_apps::unsloth_gguf::co_inference_inputs(&path)?;
        for file in &inputs {
            if !file.is_file() {
                return Err(format!(
                    "missing model input {}. Omit --input for the in-tree checkpoint.",
                    file.display()
                )
                .into());
            }
        }
        outputs.protect_inputs(&inputs.each_ref().map(|p| Some(p.as_path())))?;
        (
            Checkpoint::unsloth(&path)?,
            "Unsloth UD-Q4_K_M integer submatrices (reduced model)",
        )
    } else {
        (Checkpoint::in_tree(), "in-tree INT4 MoE")
    };
    let key = bank.model_vk();
    let mut session = CoInferenceSession::new(&bank, profile)?;
    if let Some(name) = engine {
        if name != "cpu" {
            session = session.with_stage1_engine(Fleet::open(&name)?.into_backend())?;
            println!("  resident Stage 1 on {name} for complete {EPOCH_SIZE}-token epochs");
        }
    }
    println!(
        "SPLIFF unit-test fixture  ·  {name}  ·  {} layers  ·  top 2 of 4 experts  ·  {VOCAB} token IDs",
        key.layers()
    );
    println!(
        "  {tokens} tokens  {turns} turns  setup {:.3} ms  model {}",
        start.elapsed().as_secs_f64() * 1e3,
        blake3::Hash::from(key.digest())
    );
    let streaming = Instant::now();
    stream(&bank, &mut session, tokens, turns)?;
    let sealing = Instant::now();
    let receipt = session.seal(&bank, profile)?;
    let finish = Instant::now();
    println!("  seal {:.3} ms", (finish - sealing).as_secs_f64() * 1e3);
    println!(
        "  checkpoint wall time {:.3} ms (stream + seal), {:.3} ms including setup, {:.1} tok/s including setup",
        (finish - streaming).as_secs_f64() * 1e3,
        (finish - start).as_secs_f64() * 1e3,
        tokens as f64 / (finish - start).as_secs_f64()
    );
    let public = key.to_bytes();
    drop(bank);
    let vk = ModelCommitment::from_bytes(&public)?;
    verify_fixture(&vk, &receipt.statement, &receipt.receipt_bytes)?;
    outputs.prepare(&receipt.statement, || Ok(public))?;
    outputs.publish(&receipt.receipt_bytes)
}
