//! Application entry points share one engine selection and receipt path.
mod chain;
mod co_inference;
mod co_spliff;
mod qwen4_full;
mod solana;
use spliff_apps::{
    ecdsa, hashes, pq_sigs, recursion, rv64im, solana_slot, zkml_and_contracts, Result, Witness,
};
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile, PROOF_MAGIC};
use spliff_ffi::{fleet::Fleet, parse_privacy};
use spliff_prover::{try_prove_relation_with_profile, FusedTableEngine};
use spliff_verify::VerifierKey;
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use zeroize::{Zeroize, Zeroizing};

pub const HELP: &str = r#"Quick start
  spliff demo [all|shielded|pq|rv64im|recursion]
  spliff cospliff spl|shielded|simon128 [--srel FILE --statement FILE --out FILE]
  spliff cospliff gram128|gram1024|blake3|sha256|all [--csv]
             Local REP3 simulation. The input owner finalizes wide traces.
             --privacy controls the owner's folded proof only.
             Append --profile co-spliff when verifying direct three-party receipts.
             Hash traces and Gram experiments omit receipts.
  spliff contract shielded-transfer --srel note.srel --statement note.pub --out note.proof
  spliff verify note.srel note.pub note.proof

spliff SUITE WORKLOAD [--rows N] [--input PATH]
  recursion  aggregate [--rows 1..64] [--profile compact|zero-abort]
             [--slot-product ntt16|schoolbook] (default ntt16)
             Verify fresh direct product receipts in one folded proof.
             --srel writes a generated product key for spliff verify.
             Large CPU workload even with one child. Defaults to compact.
             chain [--steps N] [--profile compact|zero-abort] [--engine E] [--tip FILE]
             Extend a hash chain by one fresh product receipt and one
             BLAKE3 state step per extension, two folded proofs each.
             Defaults to 3 steps on CPU. --tip saves every extension.
             chain --replay FILE verifies the history from genesis.
             --expect-tags 1,3,5 pins the ordered bytes during replay.
             --expect-head HEX pins the 32-byte step digest.
  hashes     sha256 | blake3 | simon128 | keccak [--fastbool]
  ecdsa      p256-passkey | secp256k1 [--count N] (default 1)
             Deterministic test credentials. The passkey profile requires
             user verification. Ethereum exposes the recovered key and v.
  pq         slh-dsa-64 | leanxmss-sha256 | leanxmss-blake3 | ml-dsa-44 | lamport-blake3
             slh-dsa-shake-128s [--count 1..192] | ed25519 [--count 1..1024]
             bls12-381-quorum   one FastFinal certificate, 644 validators
             slh-dsa-64 and leanXMSS require --input BATCH.
             SHAKE, Ed25519 and BLS default to one built-in example.
             --fold-k 1024   wide linked fold (CPU unless --engine names a device)
             verify SUITE PUBLIC_RECORDS RECEIPT [--sample-blocks FILE] [--profile PROFILE]
             Concatenate public key and 32-byte message per record, plus the
             u32 LE index for leanXMSS. ML-DSA-44 uses one sample block per
             record unless FILE supplies a nonzero count byte per record.
             Ed25519 uses one shared key. BLS uses an 81-byte rank bitmap
             followed by the 43-byte vote.
  rv64im     fibonacci | sha256 | chacha20 | ipv4 | mul_chain50 | mul_chain88 | ram_pointer_chase
             sha2-chain | sha3-chain  [--iters 1..32768] [--input SEED | --seed HEX]
             SHA-256 or Keccak-256, default 2 iterations on 32 zero bytes.
             Supply 32 raw seed bytes in a file or 64 hexadecimal digits.
             btreemap [--ops 1..16384]   insertions, default 16
             --rows also accepts the hash or insertion count for these guests.
             image --input IMAGE --rows N   flat RV64IM binary linked at 0x10000
             verify-image N IMAGE STATEMENT RECEIPT   derive the key by re-execution
             rollup-block [--input FILE] | rollup-chain [--blocks N] [--input FILE]
             One folded execution proof. Input has two u32 balances, a 32-byte
             sibling and two u32 transfers per block (little endian).
             --fold-k 1024   wide linked fold (CPU by default, at least 513 active rows)
             verify-rollup N STATEMENT RECEIPT   derive the key from the guest
  solana     482653434 | 482658242    --input SOLCAP_DIR [--full-trace FILE]
             Prove the signed ledger, certificate, bank and one net change.
             The single-frame sBPF guest assumes signer privileges and
             does not replay the historical transaction.
             --full-trace replaces the bundled transfer selection.
             verify SLOT RELATION.srel STATEMENT RECEIPT --pre-lattice-digest HEX
             (--vk-digest HEX | --input SOLCAP_DIR [--full-trace FILE])
             [--require-finality] [--profile PROFILE]
             Supply independent trusted digests. Only 482658242 has same-slot finality.
             A slot --replay also requires --pre-lattice-digest HEX.
  solana-vm  spl-transfer (default) | system-transfer | arithmetic
             text-v3 | text-v2   --input RAW_TEXT [--rows STEP_LIMIT]
             SLOT --input SOLCAP_DIR --full-trace FILE
             Prove a selected net change against the captured bank hash.
  zkml       qwen4-full --input GGUF_DIRECTORY --prompt ID[,ID...] --tokens N
             [--engine cpu|cuda|metal|vulkan|cpu+cuda|cpu+metal|cpu+vulkan]
             [--statement FILE --out FILE] [--tamper]
             With cpu+GPU the GPU runs generation and the composite schedules
             proving on that same device and the host.
             Generate and prove greedy Qwen4 Q20 tokens. Use --forward-only
             for generation without a receipt or --check-trace to validate
             the generated witness without sealing. Reports JSON timings.
             qwen4-full --input GGUF_DIRECTORY --verify FILE --statement FILE
             [--profile compact|zero-abort|stat-lhl] [--tamper]
             co-infer --input GGUF_DIRECTORY --trace Q8_FILE [--out FILE]
             [--engine cpu|metal|cpu+metal]
             [--statement FILE] [--model-pub FILE] [--profile compact|zero-abort|stat-lhl]
             40 Qwen4 integer MoE blocks per token. Public inputs, winners and mixed outputs.
             co-infer --input GGUF_DIRECTORY --verify FILE --statement FILE [--tamper]
             co-infer --fixture --tokens 1..65536 [--turns N] [--input GGUF_OR_DIRECTORY]
             [--engine cpu|metal|cpu+metal]  (full epochs, default cpu)
             [--profile compact|zero-abort|stat-lhl] [--tamper] [--out FILE]
             [--statement FILE --model-pub FILE]
             Stream the in-tree integer MoE or an authenticated GGUF submatrix demo.
             Defaults to 64 tokens and compact. Save all three files for offline use.
             co-infer --fixture --verify FILE --statement FILE --model-pub FILE [--profile PROFILE]
             Check a pinned model.pub or ud-q4km.pub and a public token log.
             unsloth-q4km --input DIRECTORY [--layer 0..39] [--position N]
             Integer GGUF projections for all eight ranks and shared expert.
             unsloth-q4km-routers --input DIRECTORY   all captured top-eight decisions
             qwen4-35b-routers --input CHECKPOINT_DIRECTORY
             qwen4-35b-greedy --input CHECKPOINT_DIRECTORY [--rows 1..16]
             Decision proofs against digests of captured private scores.
             qwen4-35b-down | qwen4-35b-expert | qwen4-35b-top8 | qwen4-35b-moe
             --input CHECKPOINT_DIRECTORY [--rows 1..64] (default 48)
             Layer 0, last prefix position. Prove the first down projection,
             both first-expert matrices, all eight pairs or all 21 MoE products.
             qwen4-35b-a3b --input CHECKPOINT_DIRECTORY [--rows 16..64]
             Inspect private routed projections from a captured trace.
  contract   shielded-transfer | semvm | weth9 | spl | certified-opt | auction
             sbpf-spl-transfer | sbpf-system-transfer
             flow | homomorphic-delegation | heterogeneous-dag

Options
  --profile compact|zero-abort|stat-lhl
             Demos, recursion and shielded transfers default to compact.
             Other workloads default to zero-abort.
  --engine auto (default) tries CUDA, Metal, Vulkan, then CPU
  --engine cpu|metal|cuda|vulkan|xdna2|composite or a list such as cpu+vulkan+xdna2
  --privacy structural|constant-time (default structural, constant is an alias)
             For identical inputs and coins both modes produce the same receipt.
             Structural mode allows witness-dependent timing and cache accesses.
             Constant-time pads selected operations and scrubs engine scratch.
             Both modes mask standalone direct and folded transcripts.
  --stage1   reduce tables and print panel counts without producing a receipt
  --sample   inspect local equations, including every signature root
  --trace    consume all input batches without proving
  --srel FILE   save the relation
  --statement FILE   save the public statement
  --out FILE    save a verified receipt
  --replay FILE   check a saved receipt against the same workload on CPU
spliff verify RELATION.srel STATEMENT RECEIPT [--profile PROFILE] [--vk-digest HEX]
             Solana captures require solana verify. Solana VM keys require --vk-digest.
             Pin compact, zero-abort, stat-lhl, stat-lhl-72 or co-spliff.
             Direct three-party receipts require explicit co-spliff selection."#;

fn option_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next()
        .filter(|v| !v.is_empty() && !v.starts_with("--"))
        .ok_or_else(|| format!("missing value after {flag}").into())
}

// Keep the previous file intact until the operation succeeds. Exclusive
// sibling files also catch duplicate destinations before proving starts.
struct Output {
    file: File,
    tmp: PathBuf,
    path: PathBuf,
}

impl Output {
    fn open(path: PathBuf) -> Result<Self> {
        let path = match fs::metadata(&path) {
            Ok(meta) if meta.is_file() => path.canonicalize()?,
            Ok(_) => return Err(format!("expected a file at {}", path.display()).into()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => path,
            Err(e) => return Err(e.into()),
        };
        let mut name = path.file_name().ok_or("invalid output path")?.to_owned();
        name.push(format!(".spliff-{}.tmp", std::process::id()));
        let tmp = path.with_file_name(name);
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.open(&tmp)
            .map_err(|e| format!("cannot stage output {}: {e}", path.display()))?;
        Ok(Self { file, tmp, path })
    }

    fn publish(mut self) -> Result<()> {
        self.file.flush()?;
        fs::rename(&self.tmp, &self.path)?;
        self.tmp.clear();
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if !self.tmp.as_os_str().is_empty() {
            if let Err(e) = fs::remove_file(&self.tmp) {
                eprintln!("cannot remove {}: {e}", self.tmp.display());
            }
        }
    }
}

#[derive(Default)]
struct Outputs {
    srel: Option<Output>,
    statement: Option<Output>,
    out: Option<Output>,
}

impl Outputs {
    fn open(
        srel: Option<PathBuf>,
        statement: Option<PathBuf>,
        out: Option<PathBuf>,
    ) -> Result<Self> {
        Ok(Self {
            srel: srel.map(Output::open).transpose()?,
            statement: statement.map(Output::open).transpose()?,
            out: out.map(Output::open).transpose()?,
        })
    }

    fn protect_inputs(&self, inputs: &[Option<&Path>]) -> Result<()> {
        let outputs = [&self.srel, &self.statement, &self.out];
        if outputs.iter().all(|f| f.is_none()) {
            return Ok(());
        }
        for path in inputs.iter().flatten() {
            let input = path.canonicalize()?;
            if outputs.into_iter().flatten().any(|f| f.path == input) {
                return Err(format!("output would overwrite input {}", path.display()).into());
            }
        }
        Ok(())
    }

    fn prepare(&mut self, statement: &[u8], encode: impl FnOnce() -> Result<Vec<u8>>) -> Result<()> {
        if let Some(file) = &mut self.statement {
            file.file.write_all(statement)?;
        }
        if let Some(file) = &mut self.srel {
            file.file.write_all(&encode()?)?;
        }
        Ok(())
    }

    fn publish(mut self, proof: &[u8]) -> Result<()> {
        if let Some(file) = &mut self.out {
            file.file.write_all(proof)?;
        }
        for file in [self.srel, self.statement, self.out].into_iter().flatten() {
            file.publish()?;
        }
        Ok(())
    }
}

fn inspect(w: &Witness, all: bool) -> Result<()> {
    let streams = w.streams();
    if streams.len() != w.srel.tables.len() || streams.is_empty() {
        return Err("expected one stream per table".into());
    }
    for (t, s) in w.srel.tables.iter().zip(streams) {
        let n = s.total_rows();
        if n == 0 {
            return Err(format!("empty table {}", t.name).into());
        }
        let width = t.num_hints as usize;
        let pw = (t.public_ties as usize).div_ceil(32);
        let every = matches!(
            t.name.as_str(),
            "tree_root"
                | "slh_record"
                | "challenge"
                | "votor_bls_agg"
                | "ed25519_leader"
                | "ed25519_message"
        );
        let mut samples = vec![0, n / 2, n - 1];
        samples.dedup();
        let batch = if all || every {
            let bits = width.saturating_add(pw.saturating_mul(32)).max(1);
            let capacity = (16_777_216 / bits).clamp(32, 8192) / 32 * 32;
            n.min(capacity as u64) as usize
        } else {
            1
        };
        let mut words = vec![0; pw * batch];
        let mut planes = Zeroizing::new(vec![0; width * batch.div_ceil(32)]);
        let mut evaluator = t.row_evaluator()
            .ok_or_else(|| format!("invalid schedule for {}", t.name))?;
        let mut visit = |start: u64| -> Result<()> {
            let k = (n - start).min(batch as u64) as usize;
            let pitch = k.div_ceil(32);
            let a = &mut words[..k * pw];
            let b = &mut planes[..width * pitch];
            // Some streams only OR live bits into their destination.
            if start != 0 {
                a.fill(0);
                b.fill(0);
            }
            s.fill_batch(start, k, a, b);
            if all {
                std::hint::black_box((&*a, &*b));
            }
            let mut check = |i: u64| -> Result<()> {
                evaluator.evaluate_packed(a, b, k, (i - start) as usize)
                    .map(|_| ())
                    .ok_or_else(|| format!("{} row {i} failed local constraints", t.name).into())
            };
            let end = start + k as u64;
            if every {
                (start..end).try_for_each(check)
            } else {
                samples.iter().copied()
                    .filter(|i| (start..end).contains(i))
                    .try_for_each(&mut check)
            }
        };
        if all || every {
            for start in (0..n).step_by(batch) {
                visit(start)?;
            }
        } else {
            for &start in &samples {
                visit(start)?;
            }
        }
    }
    Ok(())
}

fn profile_name(profile: TerminalProfile) -> &'static str {
    match profile {
        TerminalProfile::CompactZk => "compact",
        TerminalProfile::ZeroAbortZk => "zero-abort",
        TerminalProfile::StatisticalLhlZk => "stat-lhl",
        TerminalProfile::StatisticalLhlZk72 => "stat-lhl-72",
        TerminalProfile::CoSpliffZk => "co-spliff",
    }
}

fn parse_verify_profile(value: &str) -> Result<TerminalProfile> {
    match value {
        "stat-lhl-72" => Ok(TerminalProfile::StatisticalLhlZk72),
        "co-spliff" => Ok(TerminalProfile::CoSpliffZk),
        _ => parse_profile(value).map_err(|_| {
            "expected --profile compact|zero-abort|stat-lhl|stat-lhl-72|co-spliff".into()
        }),
    }
}

fn parse_profile(value: &str) -> Result<TerminalProfile> {
    Ok(match value {
        "compact" => TerminalProfile::CompactZk,
        "zero-abort" => TerminalProfile::ZeroAbortZk,
        "stat-lhl" => TerminalProfile::StatisticalLhlZk,
        _ => return Err("expected --profile compact|zero-abort|stat-lhl".into()),
    })
}

// Only peek at the two tags before timing. The verifier parses the complete
// receipt, including the profile-specific size and column restrictions.
fn receipt_header(proof: &[u8], required: Option<TerminalProfile>) -> Result<(TerminalProfile, u8)> {
    let Some(&[tag, mode]) = proof.strip_prefix(PROOF_MAGIC).and_then(|b| b.get(64..66)) else {
        return Err("malformed SPLF60 receipt".into());
    };
    let profile = if required == Some(TerminalProfile::CoSpliffZk) {
        TerminalProfile::from_co_spliff_tag(tag)
    } else {
        TerminalProfile::from_tag(tag)
    }
    .ok_or("unknown or unexpected terminal profile")?;
    if required.is_some_and(|expected| expected != profile) {
        return Err("receipt has the wrong terminal profile".into());
    }
    let columns = match (mode, profile) {
        (2, _) => 1,
        (_, TerminalProfile::CoSpliffZk) => return Err("expected a direct co-spliff receipt".into()),
        (0, _) => 0,
        (4 | 6, _) => mode - 1,
        _ => return Err("unexpected receipt mode".into()),
    };
    Ok((profile, columns))
}

fn verify(
    vk: &VerifierKey,
    statement: &[u8],
    proof: &[u8],
    prove_time: Option<Duration>,
    required: Option<TerminalProfile>,
) -> Result<()> {
    let (profile, columns) = receipt_header(proof, required)?;
    if matches!(columns, 3 | 5) {
        vk.warm_folded();
    }
    let start = Instant::now();
    let valid = if columns == 0 {
        vk.verify_with_profile(statement, proof, profile)
    } else {
        vk.verify_hiding(statement, proof, profile)
    };
    if !valid {
        return Err("receipt rejected".into());
    }
    let us = start.elapsed().as_secs_f64() * 1e6;
    let latency = if us < 1000.0 {
        format!("{us:.1} µs")
    } else {
        format!("{:.3} ms", us / 1000.0)
    };
    if prove_time.is_some() {
        let changed = statement.get(1..).unwrap_or(&[0]);
        if vk.verify_with_profile(changed, proof, profile) {
            return Err("verifier accepted a changed statement".into());
        }
    }
    let (mode, transcript) = if vk.masks_transcript(proof) {
        ("standalone", "masked")
    } else {
        eprintln!("  Replay binds a digest of unmasked witness images, which can reveal a witness match.");
        ("replay-bound", "unmasked")
    };
    let timing = prove_time.map_or(String::new(), |t| {
        format!("  prove {:.3} ms", t.as_secs_f64() * 1e3)
    });
    println!(
        "  {}  {} bytes ({:.2} KiB){timing}  {mode} verify {latency}  columns={columns} transcript={transcript}  vk={}  ✓",
        profile_name(profile),
        proof.len(),
        proof.len() as f64 / 1024.0,
        blake3::Hash::from(vk.vk_digest)
    );
    Ok(())
}

fn prove(
    w: Witness,
    vk_digest: [u8; 32],
    backend: &dyn FusedTableEngine,
    privacy: PrivacyMode,
    profile: TerminalProfile,
    outputs: Outputs,
    prepared: Option<Duration>,
) -> Result<()> {
    let streams = w.streams();
    let start = Instant::now();
    let proof =
        try_prove_relation_with_profile(backend, &w.srel, &w.statement, &streams, privacy, profile)
            .map_err(|e| format!("{} could not prove {} ({e:?})", backend.name(), w.srel.name))?;
    let elapsed = start.elapsed();
    if let Some(prepared) = prepared {
        println!(
            "  Total including child generation and circuit preparation {:.3} ms",
            (prepared + elapsed).as_secs_f64() * 1e3
        );
    }
    let vk = VerifierKey::from_srel_with_digest(w.srel, vk_digest);
    verify(&vk, &w.statement, &proof, Some(elapsed), Some(profile))?;
    outputs.publish(&proof)
}

fn check_chain_profile(profile: TerminalProfile) -> Result<()> {
    if matches!(profile, TerminalProfile::CompactZk | TerminalProfile::ZeroAbortZk) {
        Ok(())
    } else {
        Err("choose compact or zero-abort for the product demo".into())
    }
}

fn recursive_witness(
    backend: &dyn FusedTableEngine,
    children: usize,
    profile: TerminalProfile,
    product: recursion::SlotProduct,
    privacy: PrivacyMode,
) -> Result<Witness> {
    check_chain_profile(profile)?;
    let receipts = recursion::batch_with_privacy(backend, children, profile, privacy)?;
    let w = recursion::aggregate_proofs(&receipts, profile, product)?;
    let wires: u128 = w
        .srel
        .tables
        .iter()
        .zip(w.streams())
        .map(|(t, s)| u128::from(t.num_wires) * u128::from(s.total_rows()))
        .sum();
    println!(
        "{children} verified children · {wires} wires · {:.1} per child · {} public bytes",
        wires as f64 / children as f64,
        w.statement.len()
    );
    Ok(w)
}

fn demo(
    which: &str,
    backend: &dyn FusedTableEngine,
    profile: TerminalProfile,
    privacy: PrivacyMode,
    start: Instant,
) -> Result<()> {
    const DEMOS: [&str; 4] = ["shielded", "pq", "rv64im", "recursion"];
    if which != "all" && !DEMOS.contains(&which) {
        return Err("expected demo [all|shielded|pq|rv64im|recursion]".into());
    }
    println!(
        "SPLIFF demo  ·  {} selected  ·  experimental proofs",
        backend.name()
    );
    for name in DEMOS {
        if which != "all" && which != name {
            continue;
        }
        if name == "recursion"
            && which == "all"
            && !matches!(
                profile,
                TerminalProfile::CompactZk | TerminalProfile::ZeroAbortZk
            )
        {
            println!(
                "Skipping recursion for this profile. Choose compact or zero-abort to include it."
            );
            continue;
        }
        let (label, w) = match name {
            "shielded" => (
                "Shielded transfer · payment + change · BLAKE3 commitments and nullifier",
                zkml_and_contracts::contract("shielded-transfer", 1)?,
            ),
            "pq" => (
                "Lamport–BLAKE3 · two one-time signatures on byte messages",
                pq_sigs::batch("lamport-blake3", None, Some(2))?,
            ),
            "recursion" => (
                "SPLF60 · direct product receipt verified inside a folded proof",
                recursive_witness(backend, 1, profile, recursion::SlotProduct::default(), privacy)?,
            ),
            "rv64im" => (
                "Fibonacci recurrence · circuit specialized to one RV64IM loop · 34 retirements",
                rv64im::execute("fibonacci", 34)?,
            ),
            _ => unreachable!(),
        };
        println!("\n{label}");
        let digest = w.srel.vk_digest();
        prove(w, digest, backend, privacy, profile, Outputs::default(), None)?;
    }
    println!(
        "\nAll selected proofs verified in {:.1} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let total = Instant::now();
    let suite = args.next().ok_or(HELP)?;
    if suite == "cospliff" {
        return co_spliff::run(args);
    }
    if suite == "verify" {
        let srel = args.next().ok_or(HELP)?;
        let statement = args.next().ok_or(HELP)?;
        let receipt = args.next().ok_or(HELP)?;
        let (mut profile, mut expected) = (None, None);
        while let Some(k) = args.next() {
            match k.as_str() {
                "--profile" if profile.is_none() => {
                    profile = Some(parse_verify_profile(&option_value(&mut args, &k)?)?)
                }
                "--vk-digest" if expected.is_none() => {
                    expected = Some(solana::digest(&option_value(&mut args, &k)?)?)
                }
                _ => return Err(HELP.into()),
            }
        }
        let key = recursion::key::decode(&fs::read(srel)?).ok_or("invalid .srel")?;
        if key.srel.name.starts_with("solana/")
            || key.srel.tables.iter().any(|t| t.name == "solana_block")
        {
            return Err(
                "use spliff solana verify with an expected slot and pre-lattice digest".into(),
            );
        }
        if key.srel.name.starts_with("solana-vm/") && expected.is_none() {
            return Err("Solana VM verification requires a trusted --vk-digest HEX".into());
        }
        if expected.is_some_and(|digest| digest != key.vk_digest) {
            return Err("unexpected verification key".into());
        }
        return verify(&key, &fs::read(statement)?, &fs::read(receipt)?, None, profile);
    }
    let mut args = args.peekable();
    let name = if suite == "solana-vm" && args.peek().is_none_or(|s| s.starts_with('-')) {
        "spl-transfer".to_owned()
    } else if suite == "demo" && args.peek().is_none_or(|s| s.starts_with('-')) {
        "all".to_owned()
    } else {
        args.next().ok_or(HELP)?
    };
    if suite == "solana" && name == "verify" {
        return solana::run(args);
    }
    if suite == "pq" && name == "verify" {
        let algorithm = args.next().ok_or(HELP)?;
        let records = fs::read(args.next().ok_or(HELP)?)?;
        let receipt = fs::read(args.next().ok_or(HELP)?)?;
        let mut blocks = None;
        let mut profile = None;
        while let Some(k) = args.next() {
            match k.as_str() {
                "--sample-blocks" if algorithm == "ml-dsa-44" && blocks.is_none() => {
                    blocks = Some(fs::read(option_value(&mut args, &k)?)?);
                }
                "--profile" if profile.is_none() => {
                    profile = Some(parse_verify_profile(&option_value(&mut args, &k)?)?);
                }
                _ => return Err(HELP.into()),
            }
        }
        let (srel, statement) = match (algorithm.as_str(), blocks) {
            ("ml-dsa-44", Some(counts)) => pq_sigs::ml_dsa44_relation(&records, &counts)?,
            ("ml-dsa-44", None) => pq_sigs::ml_dsa44_preprocess(&records)?,
            ("ed25519", None) => pq_sigs::ed25519_relation(&records)?,
            ("bls12-381-quorum", None) => pq_sigs::bls12_381_quorum_relation(&records)?,
            _ => pq_sigs::tree_relation(&algorithm, &records)?,
        };
        let vk = VerifierKey::from_srel(srel);
        return verify(&vk, &statement, &receipt, None, profile);
    }
    if suite == "recursion" && name == "chain" {
        return chain::run(args);
    }
    if suite == "zkml" && name == "co-infer" {
        return co_inference::run(args);
    }
    if suite == "zkml" && name == "qwen4-full" {
        return qwen4_full::run(args);
    }
    if suite == "rv64im" && matches!(name.as_str(), "verify-image" | "verify-rollup") {
        let n = args.next().ok_or(HELP)?.parse()?;
        let image = if name == "verify-image" {
            Some(std::fs::read(args.next().ok_or(HELP)?)?)
        } else {
            None
        };
        let public = std::fs::read(args.next().ok_or(HELP)?)?;
        let proof = std::fs::read(args.next().ok_or(HELP)?)?;
        if args.next().is_some() {
            return Err(HELP.into());
        }
        let vk = match image {
            Some(code) => rv64im::image_verifier(&code, n, &public, &proof)?,
            None => rv64im::rollup::verifier(n, &public, &proof)?,
        };
        return verify(&vk, &public, &proof, None, None);
    }
    let rv_chain = suite == "rv64im"
        && matches!(name.as_str(), "sha2-chain" | "sha3-chain" | "sha2_chain" | "sha3_chain");
    let rv_tree = suite == "rv64im" && name == "btreemap";
    let mut seed = None;
    let rollup = suite == "rv64im"
        && matches!(
            name.as_str(),
            "rollup-block" | "state_rollup" | "rollup-chain"
        );
    let gguf = suite == "zkml" && name == "unsloth-q4km";
    let (mut layer, mut position) = (0, 0);
    let mut blocks = None;
    let mut wide = false;
    let mut full_trace = None;
    let mut pre_lattice = None;
    let vm_capture = suite == "solana-vm" && name.parse::<u64>().is_ok();
    let mut product = recursion::SlotProduct::default();
    let mut profile = None;
    let mut statement = None;
    let mut stage1 = false;
    let mut replay = None;
    let mut engine = "auto".to_owned();
    let mut privacy = PrivacyMode::default();
    let (mut sample, mut trace, mut fast) = (false, false, false);
    let (mut rows, mut input, mut out, mut srel) = (None, None, None, None);
    let mut seen = std::collections::HashSet::new();
    while let Some(k) = args.next() {
        if !seen.insert(k.clone()) {
            return Err(format!("repeated option {k}").into());
        }
        let mut val = || option_value(&mut args, &k);
        if suite == "demo" && !matches!(k.as_str(), "--engine" | "--profile" | "--privacy") {
            return Err(format!("unexpected demo option {k}").into());
        }
        match k.as_str() {
            "--slot-product" if suite == "recursion" => {
                product = match val()?.as_str() {
                    "ntt16" => recursion::SlotProduct::Ntt16,
                    "schoolbook" => recursion::SlotProduct::Schoolbook,
                    _ => return Err("expected --slot-product ntt16|schoolbook".into()),
                }
            }
            "--layer" if gguf => layer = val()?.parse()?,
            "--position" if gguf => position = val()?.parse()?,
            "--profile" => profile = Some(parse_profile(&val()?)?),
            "--engine" => engine = val()?,
            "--privacy" => privacy = parse_privacy(&val()?)?,
            "--stage1" => stage1 = true,
            "--replay" => replay = Some(PathBuf::from(val()?)),
            "--sample" => sample = true,
            "--trace" => trace = true,
            "--fastbool" if suite == "hashes" => fast = true,
            "--fold-k" if matches!(suite.as_str(), "rv64im" | "pq") => {
                if val()? != "1024" {
                    return Err("expected --fold-k 1024".into());
                }
                wide = true;
            }
            "--seed" if rv_chain => seed = Some(*blake3::Hash::from_hex(val()?)?.as_bytes()),
            "--iters" if rv_chain => rows = Some(val()?.parse::<usize>()?),
            "--ops" if rv_tree => rows = Some(val()?.parse::<usize>()?),
            "--blocks" if rollup && name == "rollup-chain" => {
                blocks = Some(val()?.parse::<usize>()?)
            }
            "--count" if matches!(suite.as_str(), "ecdsa" | "pq") && rows.is_none() => {
                rows = Some(val()?.parse::<usize>()?)
            }
            "--rows" if suite != "ecdsa" && (suite != "pq" || rows.is_none()) => {
                rows = Some(val()?.parse::<usize>()?)
            }
            "--pre-lattice-digest" if suite == "solana" => {
                pre_lattice = Some(solana::digest(&val()?)?)
            }
            "--full-trace" if suite == "solana" || vm_capture => {
                full_trace = Some(PathBuf::from(val()?))
            }
            "--input" => input = Some(PathBuf::from(val()?)),
            "--statement" => statement = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--srel" => srel = Some(PathBuf::from(val()?)),
            _ => return Err(format!("unknown argument {k}").into()),
        }
    }
    if suite == "demo" {
        return demo(
            &name,
            Fleet::open(&engine)?.backend(),
            profile.unwrap_or(TerminalProfile::CompactZk),
            privacy,
            total,
        );
    }
    if suite == "recursion" {
        if name != "aggregate" {
            return Err("expected recursion aggregate or chain".into());
        }
        if input.is_some() || trace || sample || stage1 || replay.is_some() {
            return Err("recursion generates fresh child proofs. Use --srel, --statement and --out to save the outer receipt".into());
        }
        let mut outputs = Outputs::open(srel, statement, out)?;
        let fleet = Fleet::open(&engine)?;
        let backend = fleet.backend();
        let profile = profile.unwrap_or(TerminalProfile::CompactZk);
        let start = Instant::now();
        let count = rows.unwrap_or(1);
        println!(
            "SPLF60 recursion · {} · {} child receipts · {product:?} · experimental",
            backend.name(),
            count
        );
        let w = recursive_witness(backend, count, profile, product, privacy)?;
        let prepared = start.elapsed();
        let digest = w.srel.vk_digest();
        outputs.prepare(&w.statement, || {
            recursion::key::Program::Direct(product).encode(count, profile, digest)
        })?;
        return prove(w, digest, backend, privacy, profile, outputs, Some(prepared));
    }
    let shielded = suite == "contract" && name == "shielded-transfer";
    if suite == "solana" && replay.is_some() != pre_lattice.is_some() {
        return Err("Solana --replay requires --pre-lattice-digest HEX and vice versa".into());
    }
    if (trace || sample || stage1 || replay.is_some()) && profile.is_some() {
        return Err("--profile applies to proof generation only".into());
    }
    if (trace || sample) && (seen.contains("--engine") || seen.contains("--privacy")) {
        return Err("--sample and --trace read input streams without a proving engine".into());
    }
    if replay.is_some()
        && (trace
            || sample
            || stage1
            || out.is_some()
            || !matches!(engine.as_str(), "auto" | "cpu"))
    {
        return Err("--replay checks a receipt on CPU and cannot be combined with proving or inspection options".into());
    }
    if (trace || sample || stage1) && out.is_some()
        || [trace, sample, stage1].into_iter().filter(|&x| x).count() > 1
    {
        return Err("incompatible options".into());
    }
    if seen.contains("--rows") && (seen.contains("--iters") || seen.contains("--ops")) {
        return Err("specify the workload size only once".into());
    }
    if seed.is_some() && input.is_some() {
        return Err("choose --input or --seed".into());
    }
    let rv_image = suite == "rv64im" && name == "image";
    if rv_image && (input.is_none() || rows.is_none()) {
        return Err("rv64im image requires --input IMAGE --rows N".into());
    }
    let vm_text = suite == "solana-vm" && matches!(name.as_str(), "text-v2" | "text-v3");
    if rows.is_some() && !vm_text
        && !matches!(
            suite.as_str(),
            "hashes" | "pq" | "contract" | "rv64im" | "zkml" | "ecdsa"
        )
        || input.is_some() && !rollup && !rv_image && !rv_chain && !vm_text && !vm_capture
            && !matches!(suite.as_str(), "solana" | "pq" | "zkml")
        || rollup && rows.is_some()
    {
        return Err("option does not apply to this workload".into());
    }
    if replay.is_some() {
        if shielded || (suite == "pq" && name == "lamport-blake3") {
            return Err("fresh random inputs on each run. Use spliff verify with the saved relation, statement and proof".into());
        }
        engine = "cpu".into();
    }
    if wide {
        if !matches!(
            engine.as_str(),
            "auto" | "cpu" | "cuda" | "metal" | "vulkan"
        ) || stage1
            || sample
            || trace
            || replay.is_some()
        {
            return Err(
                "--fold-k 1024 requires CPU, CUDA, Metal or Vulkan proof generation".into(),
            );
        }
        if engine == "auto" {
            engine = "cpu".into();
        }
    }
    let mut outputs = Outputs::open(srel, statement, out)?;
    outputs.protect_inputs(&[input.as_deref(), full_trace.as_deref(), replay.as_deref()])?;
    let fleet = if sample || trace {
        None
    } else {
        Some(Fleet::open(&engine)?)
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let expert = fleet.as_ref().and_then(|f| f.xdna.clone()).map(
        |npu| -> zkml_and_contracts::ExpertKernel {
            Box::new(move |weights, x, width| Ok(npu.expert(weights, x, width)?))
        },
    );
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let expert = None;
    let start = Instant::now();
    let w = match suite.as_str() {
        "ecdsa" => ecdsa::batch(&name, rows.unwrap_or(1))?,
        "hashes" => hashes::batch(
            hashes::Hash::parse(&name)?,
            rows.unwrap_or(if name == "simon128" { 65536 } else { 16384 }),
            fast,
        )?,
        "pq" => pq_sigs::batch(&name, input.as_deref(), rows)?,
        "rv64im" if rv_chain => {
            let seed = match input {
                Some(path) => fs::read(path)?.try_into().map_err(|_| "expected a 32-byte seed")?,
                None => seed.unwrap_or([0; 32]),
            };
            let iters = rows.unwrap_or(2);
            let w = match name.as_str() {
                "sha2-chain" | "sha2_chain" => rv64im::sha2_chain(seed, iters)?,
                _ => rv64im::sha3_chain(seed, iters)?,
            };
            let digest = blake3::Hash::from_bytes(w.statement[32..64].try_into()?);
            println!("  hashes={iters} seed={} digest={digest}", blake3::Hash::from_bytes(seed));
            w
        }
        "rv64im" if rv_tree => {
            let ops = rows.unwrap_or(16);
            let w = rv64im::btreemap(ops)?;
            let checksum = u64::from_le_bytes(w.statement[296..304].try_into()?);
            println!("  insertions={ops} checksum={checksum:016x}");
            w
        }
        "rv64im" if rollup => {
            use rv64im::rollup::Chain;
            let count = if name == "rollup-chain" {
                blocks
            } else {
                Some(1)
            };
            let chain = match input {
                Some(path) => Chain::from_bytes(&std::fs::read(path)?)?,
                None => Chain::example(count.unwrap_or(2))?,
            };
            if count.is_some_and(|n| n != chain.transfers.len()) {
                return Err("input block count differs from requested count".into());
            }
            let blocks = chain.transfers.len();
            let run = rv64im::rollup::execute(chain)?;
            println!("  {} retirements", run.retirements);
            for block in run.witness.statement[..blocks * 100].chunks_exact(100) {
                let digest =
                    |i: usize| blake3::Hash::from_bytes(block[i..i + 32].try_into().unwrap());
                println!(
                    "  height={} prev_state_root={} new_state_root={} tx_batch_hash={}",
                    u32::from_le_bytes(block[96..].try_into()?),
                    digest(0),
                    digest(32),
                    digest(64)
                );
            }
            run.witness
        }
        "rv64im" if rv_image => {
            let code = std::fs::read(input.as_deref().ok_or(HELP)?)?;
            rv64im::execute_image(&code, rows.ok_or(HELP)?)?
        }
        "rv64im" => rv64im::execute(&name, rows.unwrap_or(1 << 20))?,
        "solana-vm" => {
            use solana_slot::sbpf_vm::{self, Version};
            match name.as_str() {
                "spl-transfer" | "system-transfer" => sbpf_vm::demo(name == "spl-transfer")?,
                "arithmetic" => sbpf_vm::arithmetic()?,
                _ if vm_capture => sbpf_vm::capture_transfer(
                    &input.or_else(|| std::env::var_os("SOLCAP_DIR").map(PathBuf::from))
                        .ok_or("supply SOLCAP_DIR or --input")?,
                    name.parse()?,
                    full_trace.as_deref().ok_or("supply --full-trace FILE")?,
                )?,
                "text-v2" | "text-v3" => {
                    let text = std::fs::read(input.ok_or("supply --input RAW_TEXT")?)?;
                    let version = if name == "text-v2" { Version::V2 } else { Version::V3 };
                    sbpf_vm::execute(&text, version, rows.unwrap_or(65536))?
                }
                _ => return Err("unknown solana-vm workload".into()),
            }
        }
        "solana" => solana_slot::capture_with_trace(
            &input
                .or_else(|| std::env::var_os("SOLCAP_DIR").map(PathBuf::from))
                .ok_or("supply SOLCAP_DIR or --input")?,
            name.parse()?,
            full_trace.as_deref(),
        )?,
        "zkml" if (gguf || name == "unsloth-q4km-routers") && rows.is_none() => {
            use spliff_apps::unsloth_gguf::{witness, Scope};
            let root = input.as_deref().ok_or("expected --input DIRECTORY")?;
            let scope = if gguf {
                Scope::Layer { position, layer }
            } else {
                Scope::Routers
            };
            witness(root, scope)?
        }
        "zkml" if name == "qwen4-35b-routers" && rows.is_none() => {
            let root = input.as_deref().ok_or("supply --input CHECKPOINT_DIRECTORY")?;
            zkml_and_contracts::qwen4_35b::routers(root)?
        }
        "zkml" if name == "qwen4-35b-greedy" => {
            let root = input.as_deref().ok_or("supply --input CHECKPOINT_DIRECTORY")?;
            zkml_and_contracts::qwen4_35b::greedy(root, 0..rows.unwrap_or(16))?
        }
        "zkml" if matches!(name.as_str(), "qwen4-35b-down" | "qwen4-35b-expert" | "qwen4-35b-top8" | "qwen4-35b-moe") => {
            use zkml_and_contracts::qwen4_35b::{Projections, Scope};
            let root = input.as_deref().ok_or("supply --input CHECKPOINT_DIRECTORY")?;
            let position = rows.unwrap_or(48).checked_sub(1).ok_or("empty prefix")?;
            let scope = match name.as_str() {
                "qwen4-35b-down" => Scope::Down,
                "qwen4-35b-expert" => Scope::Expert(0),
                "qwen4-35b-moe" => Scope::Moe,
                _ => Scope::Top8,
            };
            Projections { layer: 0, position, scope }.witness(root)?
        }
        "zkml" if name == "qwen4-35b-a3b" => {
            let root = input.as_deref().ok_or("supply --input CHECKPOINT_DIRECTORY")?;
            if !(sample || trace || stage1) {
                return Err("routed trace inspection requires --sample, --trace or --stage1".into());
            }
            let index = std::fs::read(root.join("index"))?;
            zkml_and_contracts::qwen_with_catalog(
                root,
                rows.unwrap_or(64),
                expert,
                zkml_and_contracts::RouterPrivacy::PrivateMlweOneHot,
                &index,
            )?
        }
        "contract" => {
            let single = shielded || matches!(name.as_str(), "sbpf-spl-transfer" | "sbpf-system-transfer");
            zkml_and_contracts::contract(&name, rows.unwrap_or(if single { 1 } else { 2048 }))?
        }
        _ => return Err(HELP.into()),
    };
    if shielded {
        println!("Shielded transfer · u64 amounts · 256-bit BLAKE3 commitments and nullifiers");
    }
    let prepared = start.elapsed();
    let encoded = w.srel.try_encode().ok_or("invalid relation encoding")?;
    let digest = blake3::hash(&encoded);
    println!(
        "{}  prepared in {:.3} ms  vk={}",
        w.srel.name,
        prepared.as_secs_f64() * 1e3,
        digest
    );
    for (t, s) in w.srel.tables.iter().zip(w.streams()) {
        println!(
            "  {}  rows={} wires={} hints={} equations={} onehot_chunks={}",
            t.name,
            s.total_rows(),
            t.num_wires,
            t.num_hints,
            t.constraints.len(),
            t.onehot_chunks.len()
        );
    }
    outputs.prepare(&w.statement, || Ok(encoded))?;
    if sample || trace {
        inspect(&w, trace)?;
        println!(
            "{} in {:.3} ms including preparation, no proof requested",
            if trace {
                "streams consumed"
            } else {
                "sampled rows passed"
            },
            start.elapsed().as_secs_f64() * 1e3
        );
        return outputs.publish(&[]);
    }
    let fleet = fleet.unwrap();
    let backend = fleet.backend();
    if stage1 {
        let statement = blake3::hash(&w.statement);
        for (i, (spec, input)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
            let (pack, _) = spliff_core::b4::layout(spec.num_wires as usize)
                .ok_or("unsupported table width")?;
            let rows = input.total_rows();
            if rows == 0 || rows.div_ceil(pack as u64) > i32::MAX as u64 / 127 {
                return Err(format!("{} has an invalid signed fold size", spec.name).into());
            }
            let index = u16::try_from(i)?;
            let seed = spliff_prover::replay_seed(digest.as_bytes(), statement.as_bytes(), index);
            let begin = Instant::now();
            let mut state = backend.prove_table_fused(index, spec, input, &seed, privacy);
            let ms = begin.elapsed().as_secs_f64() * 1e3;
            state.folded_z.zeroize();
            state.telemetry.assert_no_reread_regression();
            println!(
                "{} stage1_ms={ms:.3} panels={} digest={} workers={:?}",
                spec.name,
                state.num_panels,
                blake3::Hash::from(state.panel_commitments_digest),
                fleet.counts()
            );
        }
        return outputs.publish(&[]);
    }
    if let Some(path) = replay {
        let proof = std::fs::read(path)?;
        if let Some(pre_lattice_digest) = pre_lattice {
            let slot = name.parse()?;
            let expected = solana_slot::CaptureExpectation {
                slot,
                pre_lattice_digest,
                vk_digest: digest.into(),
            };
            let vk = solana_slot::capture_verifier(w.srel, &w.statement, expected)?;
            verify(&vk, &w.statement, &proof, None, None)?;
            solana::report(slot, solana_slot::certificate_target(slot)?);
            return outputs.publish(&[]);
        }
        let vk = if receipt_header(&proof, None)?.1 == 0 {
            let parsed = SpliffProof::from_bytes(&proof).ok_or("malformed SPLF60 receipt")?;
            if !parsed.needs_replay() || parsed.vk_digest != *digest.as_bytes()
                || parsed.statement_digest != *blake3::hash(&w.statement).as_bytes()
            {
                return Err("replay receipt does not match the workload".into());
            }
            let vk = VerifierKey::from_srel_with_digest(w.srel.clone(), digest.into());
            let replay_start = Instant::now();
            let binding =
                spliff_prover::replay_relation(backend, &vk, &w.statement, &w.streams(), privacy)
                    .map_err(|e| format!("CPU replay failed: {e:?}"))?;
            println!(
                "CPU replay {:.3} ms",
                replay_start.elapsed().as_secs_f64() * 1e3
            );
            vk.with_fold_binding(binding)
        } else {
            VerifierKey::from_srel_with_digest(w.srel, digest.into())
        };
        verify(&vk, &w.statement, &proof, None, None)?;
        return outputs.publish(&[]);
    }
    println!("  Selected engine  {}", backend.name());
    let profile = profile.unwrap_or(if shielded {
        TerminalProfile::CompactZk
    } else {
        TerminalProfile::default()
    });
    if wide {
        if !w.streams().iter().any(|s| s.total_rows() > 512) {
            return Err("--fold-k 1024 needs a table with at least 513 rows".into());
        }
        println!("  Fold K=1024");
        let start = Instant::now();
        let vk = VerifierKey::from_srel_with_digest(w.srel.clone(), *digest.as_bytes());
        let proof = spliff_prover::prove_folded_1024_with_engine(
            backend,
            &vk,
            &w.statement,
            &w.streams(),
            privacy,
            profile,
        )
        .map_err(|e| format!("K=1024 fold failed ({e:?})"))?;
        verify(
            &vk,
            &w.statement,
            &proof,
            Some(start.elapsed()),
            Some(profile),
        )?;
        return outputs.publish(&proof);
    }
    prove(w, digest.into(), backend, privacy, profile, outputs, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invoke(args: &[&str]) -> Result<()> {
        run(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn standalone_signatures() -> Result<()> {
        invoke(&["pq", "slh-dsa-shake-128s", "--count", "1", "--sample"])?;
        invoke(&["pq", "ed25519", "--count", "2", "--sample"])?;
        invoke(&["pq", "bls12-381-quorum", "--sample"])?;
        assert!(invoke(&["pq", "ed25519", "--rows", "1", "--count", "1", "--sample"]).is_err());
        assert!(invoke(&["pq", "bls12-381-quorum", "--count", "2", "--sample"]).is_err());
        Ok(())
    }

    #[test]
    fn ecdsa_examples() -> Result<()> {
        invoke(&["ecdsa", "p256-passkey", "--count", "1", "--sample"])?;
        invoke(&["ecdsa", "secp256k1", "--count", "2", "--sample"])?;
        assert!(invoke(&["ecdsa", "secp256k1", "--count", "0", "--sample"]).is_err());
        Ok(())
    }

    #[test]
    fn profile_tags_and_masked_modes_are_independent() -> Result<()> {
        let w = zkml_and_contracts::contract("spl", 1)?;
        let vk = VerifierKey::from_srel(w.srel);
        let mut header = [0u8; 76];
        header[..8].copy_from_slice(PROOF_MAGIC);
        for (tag, name) in [
            (1, "compact"), (2, "zero-abort"), (3, "stat-lhl"),
            (4, "stat-lhl-72"), (5, "co-spliff"),
        ] {
            let profile = parse_verify_profile(name)?;
            assert_eq!(profile as u8, tag);
            assert_eq!(profile_name(profile), name);
            header[72] = tag;
            for (mode, columns) in [(0, 0), (2, 1), (4, 3), (6, 5)] {
                header[73] = mode;
                assert_eq!(vk.masks_transcript(&header), columns != 0);
                assert!(!vk.verify_hiding(&w.statement, &header, profile));
                assert_eq!(receipt_header(&header, None).is_ok(), tag != 5);
                if tag == 5 && columns != 1 {
                    assert!(receipt_header(&header, Some(profile)).is_err());
                } else {
                    assert_eq!(receipt_header(&header, Some(profile))?, (profile, columns));
                }
            }
        }
        assert!(parse_profile("co-spliff").is_err());
        assert!(parse_profile("stat-lhl-72").is_err());
        Ok(())
    }

    #[test]
    fn app_statement_and_key_use_canonical_bytes() -> Result<()> {
        let w = zkml_and_contracts::contract("spl", 3)?;
        let rows = [3];
        let bits = rows[0] * w.srel.tables[0].public_ties as usize;
        let mut trailer = b"SPLIFF-APP\x01".to_vec();
        trailer.extend(3u32.to_le_bytes());
        trailer.extend(b"spl");
        trailer.extend(8u64.to_le_bytes());
        trailer.extend(3u64.to_le_bytes());
        trailer.extend(3u64.to_le_bytes());
        assert_eq!(&w.statement[bits.div_ceil(8)..], trailer);
        let check = spliff_verify::relation::check_app_statement;
        assert!(check(&w.srel, &rows, bits, &w.statement).is_some());
        assert!(check(&w.srel, &[2], bits, &w.statement).is_none());
        let bytes = w.srel.encode();
        let key = recursion::key::decode(&bytes).ok_or("invalid key")?;
        assert_eq!(key.vk_digest, *blake3::hash(&bytes).as_bytes());
        Ok(())
    }

    #[test]
    fn wide_folds_accept_both_privacy_modes() -> Result<()> {
        assert_eq!(PrivacyMode::default(), PrivacyMode::ZkStructuralZeroSkip);
        assert_eq!(parse_privacy("structural")?, PrivacyMode::default());
        for name in ["constant-time", "constant"] {
            assert_eq!(parse_privacy(name)?, PrivacyMode::ZkConstantTime);
        }
        assert!(parse_privacy("other").is_err());
        for mode in [None, Some("structural"), Some("constant-time"), Some("constant")] {
            let mut args = vec!["rv64im", "fibonacci", "--rows", "34", "--fold-k", "1024"];
            if let Some(mode) = mode {
                args.extend(["--privacy", mode]);
            }
            // Both policies must reach the same public row-count check.
            assert_eq!(
                invoke(&args).unwrap_err().to_string(),
                "--fold-k 1024 needs a table with at least 513 rows"
            );
        }
        Ok(())
    }

    #[test]
    fn failed_exports_preserve_existing_files() -> Result<()> {
        let path = std::env::temp_dir().join(format!("spliff-export-{}", std::process::id()));
        File::create_new(&path)?.write_all(b"original")?;
        let output = || Some(path.clone());
        assert!(Outputs::open(output(), output(), None).is_err());
        let mut files = Outputs::open(output(), None, None)?;
        assert!(files.protect_inputs(&[Some(&path)]).is_err());
        files.prepare(&[], || Ok(b"replacement".to_vec()))?;
        drop(files);
        assert_eq!(fs::read(&path)?, b"original");
        fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn terminal_profiles_and_checkpoint_requirement() -> Result<()> {
        for profile in ["compact", "zero-abort", "stat-lhl"] {
            assert_eq!(profile_name(parse_profile(profile)?), profile);
            invoke(&["contract", "spl", "--rows", "1", "--engine", "cpu", "--profile", profile])?;
        }
        assert!(invoke(&["zkml", "qwen4-35b-a3b", "--sample"]).is_err());
        Ok(())
    }

    #[test]
    fn rv64im_operation_counts() -> Result<()> {
        let seed = "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";
        invoke(&["rv64im", "sha2-chain", "--iters", "2", "--seed", seed, "--sample"])?;
        invoke(&["rv64im", "sha3-chain", "--rows", "2", "--sample"])?;
        invoke(&["rv64im", "btreemap", "--ops", "16", "--sample"])?;
        for args in [
            &["rv64im", "sha2-chain", "--iters", "2", "--rows", "2"][..],
            &["rv64im", "sha3-chain", "--seed", "1234"],
            &["rv64im", "sha3-chain", "--ops", "16"],
            &["rv64im", "btreemap", "--iters", "2"],
            &["rv64im", "btreemap", "--seed", seed],
        ] {
            assert!(invoke(args).is_err(), "{args:?}");
        }
        Ok(())
    }

    #[test]
    fn invalid_options_are_not_silently_ignored() {
        for args in [
            &["demo", "bad", "--engine", "cpu"][..],
            &["rv64im", "rollup-chain", "--blocks", "0"],
            &["rv64im", "rollup-block", "--blocks", "2"],
            &["rv64im", "rollup-block", "--rows", "500"],
            &["rv64im", "rollup-chain", "--fold-k", "1024", "--sample"],
            &["rv64im", "verify-rollup", "1"],
            &["rv64im", "verify-image", "1"],
            &["rv64im", "image", "--rows", "4"],
            &["rv64im", "image", "--input", "image.bin"],
            &["rv64im", "sha256", "--input", "image.bin"],
            &["demo", "--rows", "3"],
            &["recursion", "aggregate", "--slot-product", "invalid"],
            &["recursion", "aggregate", "--levels", "0"],
            &["recursion", "aggregate", "--rows", "0", "--engine", "cpu"],
            &[
                "recursion",
                "aggregate",
                "--profile",
                "stat-lhl",
                "--engine",
                "cpu",
            ],
            &["recursion", "aggregate", "--rows", "65", "--engine", "cpu"],
            &["recursion", "aggregate", "--input", "."],
            &["recursion", "chain", "--steps", "0"],
            &["recursion", "chain", "--steps", "4294967296"],
            &["recursion", "chain", "--steps", "1", "--steps", "2"],
            &["recursion", "chain", "--steps"],
            &["recursion", "chain", "--rows", "2"],
            &["recursion", "chain", "--expect-head", "aa"],
            &["recursion", "chain", "--expect-tags", "1,3"],
            &["recursion", "chain", "--expect-tags", "256", "--replay", "."],
            &["recursion", "chain", "--profile", "stat-lhl"],
            &["recursion", "chain", "--replay", ".", "--tip", "x"],
            &["recursion", "chain", "--replay", ".", "--engine", "metal"],
            &["recursion", "chain", "--replay", ".", "--engine", "cpu"],
            &["hashes", "blake3", "--trace", "--engine", "cpu"],
            &["hashes", "blake3", "--sample", "--privacy", "constant-time"],
            &["hashes", "blake3", "--levels", "1"],
            &["hashes", "blake3", "--out", "--sample"],
            &["hashes", "blake3", "--privacy", "constant", "--privacy", "structural"],
            &["cospliff", "spl", "--out", "--csv"],
            &["cospliff", "spl", "--csv", "--csv"],
            &["contract", "shielded-transfer", "--profile", "bad"],
            &["contract", "spl", "--rows", "1", "--engine", "auto+cpu"],
            &["contract", "spl", "--rows", "1", "--engine", "cpu", "--input", "."],
            &["zkml", "qwen4-35b-a3b", "--sample", "--input", "."],
        ] {
            assert!(invoke(args).is_err(), "{args:?}");
        }
    }
}
