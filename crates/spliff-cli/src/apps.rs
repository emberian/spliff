//! Application entry points share one engine selection and receipt path.
mod co_spliff;
mod osaka_chain;
mod payment_accumulator;
use spliff_apps::{
    hashes, osaka_evm, pq_sigs, recursion, rv64im, solana_slot, zkml_and_contracts, Result, Witness,
};
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile};
use spliff_ffi::fleet::Fleet;
use spliff_prover::{try_prove_relation_with_profile, FusedTableEngine};
use spliff_verify::VerifierKey;
use std::{
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

pub const HELP: &str = r#"Quick start
  spliff demo [all|zkml|shielded|pq|rv64im|recursion]
  spliff cospliff shielded|attention-gram [--srel FILE --statement FILE --out FILE]
  spliff cospliff gram128|gram1024|blake3|sha256|all [--csv]
             REP3 on synthetic inputs. The shielded trace goes back to the
             input owner for a folded proof. Hash and Gram cases omit receipts.
  spliff zkml attention-gram --rows 64 --profile compact
  spliff contract shielded-transfer --srel note.srel --statement note.pub --out note.proof
  spliff verify note.srel note.pub note.proof

spliff SUITE WORKLOAD [--rows N] [--input PATH] [--fastbool]
  recursion  aggregate [--rows 1..64] [--levels 1] [--profile compact|zero-abort]
             [--slot-product ntt16|schoolbook] (default ntt16)
             Verify fresh direct product receipts in one folded proof.
             --srel writes a generated product key for spliff verify.
             Large CPU workload even with one child. Defaults to compact.
  payment-accumulator chain [--steps N] | tree [--leaves K] [--tip FILE]
             Prove denomination counts and balances. The host verifies children.
             Defaults to compact, CPU, 8 payments. Use --replay FILE to verify a tip.
  hashes     sha256 | blake3 | simon128 | keccak
  pq         slh-dsa-64 | leanxmss-sha256 | leanxmss-blake3 | ml-dsa-44 | lamport-blake3
             SLH-DSA and leanXMSS require --input BATCH.
  rv64im     fibonacci | sha256 | mul_chain50 | mul_chain88 | ram_pointer_chase
             rollup-block [--input FILE] | rollup-chain [--blocks N] [--input FILE]
             One folded execution proof. Input has two u32 balances, a 32-byte
             sibling and two u32 transfers per block (little endian).
             --fold-k 1024   experimental CPU fold (at least 513 active rows)
             verify-rollup N STATEMENT RECEIPT   derive the key from the guest
  solana     482653434 | 482658242    --input SOLCAP_DIR [--full-trace FILE]
             Prove the signed ledger, certificate, bank and one sBPF transfer.
             --full-trace replaces the bundled transfer selection.
  solana-vm  spl-transfer (default) | system-transfer | arithmetic
             text-v3 | text-v2   --input RAW_TEXT [--rows STEP_LIMIT]
             SLOT --input SOLCAP_DIR --full-trace FILE
             Prove a selected net change against the captured bank hash.
  osaka      HEIGHT --input ETHCAP_DIRECTORY
  osaka-chain 26664656..26664659 | 26652316,26652317 | 26651203x4
             --input ETHCAP_DIRECTORY [--tip FILE | --replay FILE]
             [--receipts DIR] [--benchmark | --sample]
             Both range spellings include the end. xN repeats a single receipt.
             Native child verification with a two-row junction checkpoint.
             Full replay requires block receipts (default FILE.blocks).
  zkml       attention-gram [--rows 16..64]   4 x 4 integer gadget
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
             Demos, attention-gram and shielded transfers default to compact.
             Other workloads default to zero-abort.
  --engine auto (default) tries CUDA, Metal, Vulkan, then CPU
  --engine cpu|metal|cuda|vulkan|xdna2|composite or a list such as cpu+vulkan+xdna2
  --privacy constant|structural
  --stage1   reduce tables and print panel counts without producing a receipt
  --sample   inspect local equations, including every signature root
  --trace    consume all input batches without proving
  --srel FILE   save the relation
  --statement FILE   save the public statement
  --out FILE    save a verified receipt
  --replay FILE   check a saved receipt against the same workload on CPU
spliff verify RELATION.srel STATEMENT RECEIPT"#;

fn save(path: PathBuf, bytes: &[u8]) -> Result<()> {
    std::fs::File::create_new(path)?.write_all(bytes)?;
    Ok(())
}

fn inspect(w: &Witness, all: bool) -> Result<()> {
    for (t, s) in w.srel.tables.iter().zip(w.streams()) {
        let n = s.total_rows();
        if n == 0 {
            return Err(format!("empty table {}", t.name).into());
        }
        let width = t.num_hints as usize;
        let pw = (t.public_ties as usize).div_ceil(32);
        let rows: Vec<u64> = if matches!(
            t.name.as_str(),
            "tree_root" | "challenge" | "votor_bls_agg" | "ed25519_leader"
        ) {
            (0..n).collect()
        } else {
            vec![0, n / 2, n - 1]
        };
        for i in rows {
            let mut a = vec![0; pw];
            let mut b = vec![0; width];
            s.fill_batch(i, 1, &mut a, &mut b);
            let public: Vec<_> = (0..t.public_ties as usize)
                .map(|j| a[j / 32] >> (j % 32) & 1 != 0)
                .collect();
            let hints: Vec<_> = b.into_iter().map(|x| x != 0).collect();
            if !t.check_forward_satisfies_matrix(&public, &hints) {
                return Err(format!("{} row {i} failed local constraints", t.name).into());
            }
        }
        if all {
            let batch = (16_777_216 / (width + pw * 32).max(1)).clamp(32, 8192) / 32 * 32;
            let mut a = vec![0; pw * batch];
            let mut b = vec![0; width * (batch / 32)];
            for start in (0..n).step_by(batch) {
                let k = (n - start).min(batch as u64) as usize;
                s.fill_batch(start, k, &mut a[..k * pw], &mut b[..width * k.div_ceil(32)]);
                std::hint::black_box((&a, &b));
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

fn verify(
    vk: &VerifierKey,
    statement: &[u8],
    proof: &[u8],
    prove_time: Option<Duration>,
) -> Result<()> {
    let parsed = SpliffProof::from_bytes(proof).ok_or("malformed SPLF60 receipt")?;
    if matches!(parsed.columns, 3 | 4) {
        vk.warm_folded();
    }
    let start = Instant::now();
    if !vk.verify(statement, proof) {
        return Err("receipt rejected".into());
    }
    let us = start.elapsed().as_secs_f64() * 1e6;
    let latency = if us < 1000.0 {
        format!("{us:.1} µs")
    } else {
        format!("{:.3} ms", us / 1000.0)
    };
    if prove_time.is_some() {
        let mut changed = statement.to_vec();
        changed.push(0);
        if vk.verify(&changed, proof) {
            return Err("verifier accepted a changed statement".into());
        }
    }
    let mode = if parsed.needs_replay() {
        "replay-bound"
    } else {
        "standalone"
    };
    let timing = prove_time.map_or(String::new(), |t| {
        format!("  prove {:.3} ms", t.as_secs_f64() * 1e3)
    });
    println!(
        "  {}  {} bytes ({:.2} KiB){timing}  {mode} verify {latency}  ✓",
        profile_name(parsed.profile),
        proof.len(),
        proof.len() as f64 / 1024.0
    );
    Ok(())
}

fn prove(
    w: Witness,
    backend: &dyn FusedTableEngine,
    privacy: PrivacyMode,
    profile: TerminalProfile,
    out: Option<PathBuf>,
    prepared: Option<Duration>,
) -> Result<()> {
    let streams = w.streams();
    let start = Instant::now();
    let proof =
        try_prove_relation_with_profile(backend, &w.srel, &w.statement, &streams, privacy, profile)
            .map_err(|e| format!("{} could not prove {} ({e:?})", backend.name(), w.srel.name))?;
    let elapsed = start.elapsed();
    if SpliffProof::profile_from_bytes(&proof) != Some(profile) {
        return Err("prover returned the wrong terminal profile".into());
    }
    if let Some(prepared) = prepared {
        println!(
            "  Total including child generation and circuit preparation {:.3} ms",
            (prepared + elapsed).as_secs_f64() * 1e3
        );
    }
    let vk = VerifierKey::from_srel(w.srel);
    verify(&vk, &w.statement, &proof, Some(elapsed))?;
    if let Some(path) = out {
        save(path, &proof)?;
    }
    Ok(())
}

fn recursive_witness(
    backend: &dyn FusedTableEngine,
    children: usize,
    profile: TerminalProfile,
    product: recursion::SlotProduct,
) -> Result<Witness> {
    let receipts = recursion::batch(backend, children, profile)?;
    let w = recursion::aggregate_proofs(&receipts, profile, product)?;
    let wires: u64 = w
        .srel
        .tables
        .iter()
        .zip(w.streams())
        .map(|(t, s)| u64::from(t.num_wires) * s.total_rows())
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
    start: Instant,
) -> Result<()> {
    const DEMOS: [&str; 5] = ["zkml", "shielded", "pq", "rv64im", "recursion"];
    if which != "all" && !DEMOS.contains(&which) {
        return Err("expected demo [all|zkml|shielded|pq|rv64im|recursion]".into());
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
            "zkml" => (
                "Attention Gram · 4 × 4 integer gadget",
                zkml_and_contracts::attention_gram(64)?,
            ),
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
                recursive_witness(backend, 1, profile, recursion::SlotProduct::default())?,
            ),
            "rv64im" => (
                "RV64IM · Fibonacci guest · 34 retirements",
                rv64im::execute("fibonacci", 34)?,
            ),
            _ => unreachable!(),
        };
        println!("\n{label}");
        prove(w, backend, PrivacyMode::ZkConstantTime, profile, None, None)?;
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
    if suite == "osaka-chain" {
        return osaka_chain::run(args);
    }
    if suite == "cospliff" {
        return co_spliff::run(args);
    }
    if suite == "verify" {
        let bytes = std::fs::read(args.next().ok_or(HELP)?)?;
        let statement = std::fs::read(args.next().ok_or(HELP)?)?;
        let proof = std::fs::read(args.next().ok_or(HELP)?)?;
        if args.next().is_some() {
            return Err(HELP.into());
        }
        let key = recursion::key::decode(&bytes).ok_or("invalid .srel")?;
        return verify(&key, &statement, &proof, None);
    }
    let mut args = args.peekable();
    let name = if suite == "solana-vm" && args.peek().is_none_or(|s| s.starts_with('-')) {
        "spl-transfer".to_owned()
    } else if suite == "demo" && args.peek().is_none_or(|s| s.starts_with('-')) {
        "all".to_owned()
    } else {
        args.next().ok_or(HELP)?
    };
    if suite == "payment-accumulator" && matches!(name.as_str(), "chain" | "tree") {
        return payment_accumulator::run(&name, args);
    }
    if suite == "rv64im" && name == "verify-rollup" {
        let n = args.next().ok_or(HELP)?.parse()?;
        let public = std::fs::read(args.next().ok_or(HELP)?)?;
        let proof = std::fs::read(args.next().ok_or(HELP)?)?;
        if args.next().is_some() {
            return Err(HELP.into());
        }
        let vk = rv64im::rollup::verifier(n, &public, &proof)?;
        return verify(&vk, &public, &proof, None);
    }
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
    let vm_capture = suite == "solana-vm" && name.parse::<u64>().is_ok();
    let mut levels = 1usize;
    let mut product = recursion::SlotProduct::default();
    let mut profile = None;
    let mut statement = None;
    let mut stage1 = false;
    let mut replay = None;
    let mut engine = "auto".to_owned();
    let mut privacy = None;
    let (mut sample, mut trace, mut fast) = (false, false, false);
    let (mut rows, mut input, mut out, mut srel) = (None, None, None, None);
    while let Some(k) = args.next() {
        let mut val = || {
            args.next()
                .ok_or_else(|| format!("missing value after {k}"))
        };
        if suite == "demo" && !matches!(k.as_str(), "--engine" | "--profile") {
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
            "--levels" if suite == "recursion" => levels = val()?.parse()?,
            "--profile" => profile = Some(parse_profile(&val()?)?),
            "--engine" => engine = val()?,
            "--privacy" => {
                privacy = Some(match val()?.as_str() {
                    "constant" => PrivacyMode::ZkConstantTime,
                    "structural" => PrivacyMode::ZkStructuralZeroSkip,
                    _ => return Err("unknown privacy mode".into()),
                })
            }
            "--stage1" => stage1 = true,
            "--replay" => replay = Some(PathBuf::from(val()?)),
            "--sample" => sample = true,
            "--trace" => trace = true,
            "--fastbool" => fast = true,
            "--fold-k" if suite == "rv64im" => {
                if val()? != "1024" {
                    return Err("expected --fold-k 1024".into());
                }
                wide = true;
            }
            "--blocks" if rollup && name == "rollup-chain" => {
                blocks = Some(val()?.parse::<usize>()?)
            }
            "--rows" => rows = Some(val()?.parse::<usize>()?),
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
            total,
        );
    }
    if suite == "recursion" {
        if name != "aggregate" || levels != 1 {
            return Err("recursion supports direct one-column leaves at --levels 1. A second level needs a folded PCS verifier circuit".into());
        }
        if input.is_some() || fast || trace || sample || stage1 || replay.is_some() {
            return Err("recursion generates fresh child proofs. Use --srel, --statement and --out to save the outer receipt".into());
        }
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
        let w = recursive_witness(backend, count, profile, product)?;
        let prepared = start.elapsed();
        if let Some(path) = statement {
            save(path, &w.statement)?;
        }
        if let Some(path) = srel {
            let program = recursion::key::Program::Direct(product);
            save(path, &program.encode(count, profile, w.srel.vk_digest())?)?;
        }
        return prove(
            w,
            backend,
            privacy.unwrap_or(PrivacyMode::ZkConstantTime),
            profile,
            out,
            Some(prepared),
        );
    }
    let gram = suite == "zkml" && name == "attention-gram";
    let privacy = privacy.unwrap_or(if suite == "zkml" && input.is_some() {
        zkml_and_contracts::QWEN_PRIVACY
    } else {
        PrivacyMode::ZkConstantTime
    });
    let shielded = suite == "contract" && name == "shielded-transfer";
    if (trace || sample || stage1 || replay.is_some()) && profile.is_some() {
        return Err("--profile applies to proof generation only".into());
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
        || fast && suite != "hashes"
    {
        return Err("incompatible options".into());
    }
    let vm_text = suite == "solana-vm" && matches!(name.as_str(), "text-v2" | "text-v3");
    if rows.is_some() && !vm_text
        && !matches!(
            suite.as_str(),
            "hashes" | "pq" | "contract" | "rv64im" | "zkml"
        )
        || input.is_some() && !rollup && !vm_text && !vm_capture
            && !matches!(suite.as_str(), "solana" | "osaka" | "pq" | "zkml")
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
        if !matches!(engine.as_str(), "auto" | "cpu")
            || stage1
            || sample
            || trace
            || replay.is_some()
            || !matches!(privacy, PrivacyMode::ZkConstantTime)
        {
            return Err("--fold-k 1024 requires CPU proof generation with constant privacy".into());
        }
        engine = "cpu".into();
    }
    Fleet::validate(&engine)?;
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
        "hashes" => hashes::batch(
            hashes::Hash::parse(&name)?,
            rows.unwrap_or(if name == "simon128" { 65536 } else { 16384 }),
            fast,
        )?,
        "pq" => pq_sigs::batch(&name, input.as_deref(), rows)?,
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
            let run = rv64im::rollup::execute(chain)?;
            println!("  {} retirements", run.retirements);
            for block in run.witness.statement.chunks_exact(100) {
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
        "osaka" => osaka_evm::block(
            name.parse()?,
            input.as_deref().ok_or("supply --input ETHCAP_DIRECTORY")?,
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
        "zkml" if gram => {
            if input.is_some() {
                return Err(
                    "use zkml qwen4-35b-a3b --input PATH for checkpoint projections".into(),
                );
            }
            zkml_and_contracts::attention_gram(rows.unwrap_or(64))?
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
    if gram {
        println!("Attention Gram · 4 × 4 integer gadget");
    }
    println!(
        "{}  prepared in {:.3} ms",
        w.srel.name,
        start.elapsed().as_secs_f64() * 1e3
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
    if let Some(path) = statement {
        save(path, &w.statement)?;
    }
    if let Some(path) = srel {
        save(path, &w.srel.encode())?;
    }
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
        return Ok(());
    }
    let fleet = fleet.unwrap();
    let backend = fleet.backend();
    for (t, input) in w.srel.tables.iter().zip(w.streams()) {
        let (pack, _) =
            spliff_core::b4::layout(t.num_wires as usize).ok_or("unsupported table width")?;
        if input.total_rows().div_ceil(pack as u64) > i32::MAX as u64 / 127 {
            return Err(format!("{} exceeds signed fold capacity", t.name).into());
        }
    }
    if stage1 {
        let vk = w.srel.vk_digest();
        let statement = blake3::hash(&w.statement);
        for (i, (spec, input)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
            let mut h = blake3::Hasher::new_keyed(&vk);
            h.update(statement.as_bytes())
                .update(&(i as u32).to_le_bytes());
            let begin = Instant::now();
            let state = backend.prove_table_fused(
                i.try_into()?,
                spec,
                input,
                h.finalize().as_bytes(),
                privacy,
            );
            let ms = begin.elapsed().as_secs_f64() * 1e3;
            state.telemetry.assert_no_reread_regression();
            println!(
                "{} stage1_ms={ms:.3} panels={} digest={} workers={:?}",
                spec.name,
                state.num_panels,
                blake3::Hash::from(state.panel_commitments_digest),
                fleet.counts()
            );
        }
        return Ok(());
    }
    if let Some(path) = replay {
        let proof = std::fs::read(path)?;
        let mut vk = VerifierKey::from_srel(w.srel.clone());
        if SpliffProof::from_bytes(&proof)
            .ok_or("malformed SPLF60 receipt")?
            .needs_replay()
        {
            let replay_start = Instant::now();
            let binding =
                spliff_prover::replay_relation(backend, &vk, &w.statement, &w.streams(), privacy)
                    .map_err(|e| format!("CPU replay failed: {e:?}"))?;
            vk = vk.with_fold_binding(binding);
            println!(
                "CPU replay {:.3} ms",
                replay_start.elapsed().as_secs_f64() * 1e3
            );
        }
        return verify(&vk, &w.statement, &proof, None);
    }
    println!("  Selected engine  {}", backend.name());
    let profile = profile.unwrap_or(if gram || shielded {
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
        let vk = VerifierKey::from_srel(w.srel.clone());
        let proof =
            spliff_prover::folded::prove_folded_1024(&vk, &w.statement, &w.streams(), profile)
                .map_err(|e| format!("K=1024 fold failed ({e:?})"))?;
        verify(&vk, &w.statement, &proof, Some(start.elapsed()))?;
        if let Some(path) = out {
            save(path, &proof)?;
        }
        return Ok(());
    }
    prove(w, backend, privacy, profile, out, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn invoke(args: &[&str]) -> Result<()> {
        run(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn attention_profiles_and_checkpoint_requirement() -> Result<()> {
        for profile in ["compact", "zero-abort", "stat-lhl"] {
            assert_eq!(profile_name(parse_profile(profile)?), profile);
            invoke(&["zkml", "attention-gram", "--engine", "cpu", "--profile", profile])?;
        }
        assert!(invoke(&["zkml", "qwen4-35b-a3b", "--sample"]).is_err());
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
            &["payment-accumulator", "chain", "--steps", "0"],
            &["payment-accumulator", "chain", "--leaves", "3"],
            &["payment-accumulator", "tree", "--steps", "2"],
            &["payment-accumulator", "tree", "--leaves", "0"],
            &["payment-accumulator", "chain", "--profile", "stat-lhl"],
            &["hashes", "blake3", "--levels", "1"],
            &["contract", "shielded-transfer", "--profile", "bad"],
            &["zkml", "attention-gram", "--engine", "auto+cpu"],
            &["zkml", "attention-gram", "--engine", "cpu", "--input", "."],
            &["zkml", "qwen4-35b-a3b", "--sample", "--input", "."],
        ] {
            assert!(invoke(args).is_err(), "{args:?}");
        }
    }
}
