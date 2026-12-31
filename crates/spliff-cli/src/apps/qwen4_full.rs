#[cfg(not(target_family = "wasm"))]
mod device;
use super::*;
use serde_json::json;
use spliff_apps::{
    co_inference::CoInferenceReceipt,
    qwen4_full::{execution, prove, Causal, CpuBackend, FullBackend, FullQwen4IntModel},
};
use std::collections::{BTreeMap, HashSet};

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.0
}

struct Timed<'a> {
    backend: &'a mut dyn FullBackend,
    stage: &'static str,
    since: Instant,
    stages: BTreeMap<&'static str, f64>,
    launches: usize,
    hits: usize,
    causal_calls: usize,
}

impl FullBackend for Timed<'_> {
    fn causal(&mut self, rows: Causal<'_, i32>) -> Result<Option<Vec<i32>>> {
        let result = self.backend.causal(rows)?;
        self.causal_calls += usize::from(result.is_some());
        Ok(result)
    }
    fn stage(&mut self, name: &'static str) {
        let now = Instant::now();
        *self.stages.entry(self.stage).or_default() += ms(now - self.since);
        self.stage = name;
        self.since = now;
        self.backend.stage(name);
    }

    fn matvec(
        &mut self,
        name: &str,
        first: usize,
        w: &[i16],
        x: &[i32],
        y: &mut [i64],
    ) -> Result<()> {
        self.launches += 1;
        self.backend.matvec(name, first, w, x, y)
    }

    fn cached_matvec(
        &mut self,
        name: &str,
        first: usize,
        x: &[i32],
        y: &mut [i64],
    ) -> Result<bool> {
        let hit = self.backend.cached_matvec(name, first, x, y)?;
        self.hits += usize::from(hit);
        self.launches += usize::from(hit);
        Ok(hit)
    }

    fn argmax(&mut self, logits: &[i32]) -> Result<u32> {
        self.backend.argmax(logits)
    }
}

struct Options {
    input: PathBuf,
    prompt: Option<Vec<u32>>,
    steps: usize,
    engine: &'static str,
    profile: TerminalProfile,
    tamper: bool,
    forward: bool,
    check_trace: bool,
    verify: Option<PathBuf>,
    statement: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut seen = HashSet::new();
    let (mut input, mut prompt, mut steps) = (None, None, 1usize);
    let (mut engine, mut tamper, mut forward) = ("cpu", false, false);
    let (mut verify, mut statement, mut out) = (None, None, None);
    let mut profile = TerminalProfile::ZeroAbortZk;
    while let Some(flag) = args.next() {
        if !seen.insert(flag.clone()) {
            return Err(format!("duplicate {flag}").into());
        }
        let mut value = || option_value(&mut args, &flag);
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(execution::parse_prompt(&value()?)?),
            "--tokens" => steps = value()?.parse()?,
            "--engine" => {
                engine = match value()?.as_str() {
                    "cpu" => "cpu",
                    "cuda" => "cuda",
                    "metal" => "metal",
                    "vulkan" => "vulkan",
                    "cpu+cuda" => "cpu+cuda",
                    "cpu+metal" => "cpu+metal",
                    "cpu+vulkan" => "cpu+vulkan",
                    _ => return Err("qwen4-full expects cpu, cuda, metal, vulkan or cpu+GPU".into()),
                }
            }
            "--profile" => profile = parse_profile(&value()?)?,
            "--out" => out = Some(PathBuf::from(value()?)),
            "--statement" => statement = Some(PathBuf::from(value()?)),
            "--verify" => verify = Some(PathBuf::from(value()?)),
            "--tamper" => tamper = true,
            "--forward-only" => forward = true,
            "--check-trace" => (),
            _ => return Err(format!("unknown qwen4-full option {flag}").into()),
        }
    }
    let check_trace = seen.contains("--check-trace");
    if check_trace && forward {
        return Err("choose --forward-only or --check-trace".into());
    }
    if verify.is_some() {
        if statement.is_none()
            || out.is_some()
            || forward
            || check_trace
            || seen.contains("--tokens")
            || seen.contains("--engine")
        {
            return Err("use --verify FILE --statement FILE for offline verification".into());
        }
    } else {
        if prompt.is_none() || steps == 0 {
            return Err("supply --prompt ID[,ID...] and a positive --tokens count".into());
        }
        if (forward || check_trace)
            && (tamper || out.is_some() || statement.is_some() || seen.contains("--profile"))
        {
            return Err("receipt options require proof generation".into());
        }
        if out.is_some() && statement.is_none() {
            let mut path = out.clone().unwrap();
            path.add_extension("stmt");
            statement = Some(path);
        }
        if out.is_none() && statement.is_some() {
            return Err("--statement requires --out or --verify".into());
        }
    }
    Ok(Options {
        input: input.ok_or("missing --input GGUF_DIRECTORY")?,
        prompt,
        steps,
        engine,
        profile,
        tamper,
        forward,
        check_trace,
        verify,
        statement,
        out,
    })
}

pub(super) fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let opt = parse(args)?;
    let start = Instant::now();
    if let Some(file) = opt.verify {
        let model = FullQwen4IntModel::open(&opt.input)?;
        let receipt = CoInferenceReceipt {
            statement: fs::read(opt.statement.unwrap())?,
            receipt_bytes: fs::read(file)?,
        };
        let (prompt, generated) =
            prove::tokens(model.root(), &receipt.statement).ok_or("invalid Qwen4 statement")?;
        if opt.prompt.as_ref().is_some_and(|ids| ids != &prompt) {
            return Err("unexpected prompt".into());
        }
        let elapsed = execution::check(&model, &receipt, opt.profile, opt.tamper)?;
        println!(
            "{}",
            json!({"mode":"verify","prompt":prompt,"generated":generated,"profile":profile_name(opt.profile),
            "verify_ms":ms(elapsed),"statement_bytes":receipt.statement.len(),"receipt_bytes":receipt.receipt_bytes.len(),
            "tamper_rejections":if opt.tamper {25} else {0}})
        );
        return Ok(());
    }
    let prompt = opt.prompt.unwrap();
    let mut outputs = Outputs::open(None, opt.statement, opt.out)?;
    let paths = spliff_apps::unsloth_gguf::co_inference_inputs(&opt.input)?;
    outputs.protect_inputs(&paths.each_ref().map(|p| p.exists().then_some(p.as_path())))?;
    let model = FullQwen4IntModel::open(&opt.input)?.with_dense_cache(opt.engine == "cpu");
    if !opt.forward {
        if opt.steps > spliff_apps::qwen4_full::CONTEXT {
            return Err("rollout exceeds context".into());
        }
        prove::statement(model.root(), &prompt, &vec![0; opt.steps])?;
    }
    let mut cpu = CpuBackend;
    #[cfg(not(target_family = "wasm"))]
    let (cuda, mut cuda_ref, vulkan, mut vulkan_ref);
    #[cfg(target_os = "macos")]
    let (metal, mut metal_ref);
    let (backend, engine): (&mut dyn FullBackend, Option<&dyn FusedTableEngine>) = match opt.engine
    {
        "cpu" => (&mut cpu, None),
        #[cfg(not(target_family = "wasm"))]
        "vulkan" | "cpu+vulkan" => {
            vulkan = device::Route::new(spliff_vulkan::VulkanRdnaEngine::try_new()?, opt.engine, 3)?;
            vulkan_ref = vulkan.forward();
            (&mut vulkan_ref, Some(vulkan.proof()))
        }
        #[cfg(not(target_family = "wasm"))]
        "cuda" | "cpu+cuda" => {
            cuda = device::Route::new(spliff_cuda::CudaAmpereEngine::try_new()?, opt.engine, 1)?;
            cuda_ref = cuda.forward();
            (&mut cuda_ref, Some(cuda.proof()))
        }
        #[cfg(target_os = "macos")]
        "metal" | "cpu+metal" => {
            metal = device::Route::new(spliff_metal::MetalAmxEngine::try_new()?, opt.engine, 4)?;
            metal_ref = metal.forward();
            (&mut metal_ref, Some(metal.proof()))
        }
        name => return Err(format!("{name} unavailable").into()),
    };
    let init = start.elapsed();
    let begin = Instant::now();
    let mut timed = Timed {
        backend,
        stage: "setup",
        since: begin,
        stages: BTreeMap::new(),
        launches: 0,
        hits: 0,
        causal_calls: 0,
    };
    let generation = if opt.forward {
        None
    } else {
        Some(execution::generate(&model, &prompt, opt.steps, &mut timed)?)
    };
    let generated = if let Some(run) = &generation {
        run.generated.clone()
    } else {
        // Discard finished traces during inference-only sweeps. Only the
        // decoder state and generated IDs need to survive the next step.
        use spliff_apps::qwen4_full::{DecodeState, CONTEXT};
        if prompt.len().saturating_add(opt.steps - 1) > CONTEXT {
            return Err("rollout exceeds context".into());
        }
        let mut state = DecodeState::default();
        let mut ids = Vec::with_capacity(opt.steps);
        for i in 0..prompt.len() + opt.steps - 1 {
            let token = prompt
                .get(i)
                .copied()
                .unwrap_or_else(|| *ids.last().unwrap());
            let row = model.decode(&mut state, token, &mut timed)?;
            if i + 1 >= prompt.len() {
                ids.push(row.head.next_token_id);
            }
        }
        ids
    };
    timed.stage("done");
    let elapsed = begin.elapsed();
    let mut report = json!({"mode":if opt.forward {"forward"} else if opt.check_trace {"check-trace"} else {"prove"},
        "engine":opt.engine, "prompt":prompt,"generated":generated,
        "init_ms":ms(init),"forward_ms":ms(elapsed),"forward_components_ms":timed.stages,
        "matvec_calls":timed.launches,"cached_calls":timed.hits,"causal_calls":timed.causal_calls});
    if let Some(generation) = generation {
        let proof_start = Instant::now();
        if opt.check_trace {
            prove::check_trace(&model, &generation.trace, &prompt, &generated)?;
            report["check_trace_ms"] = json!(ms(proof_start.elapsed()));
            println!("{report}");
            return Ok(());
        }
        let receipt = execution::seal(&model, &prompt, &generation, opt.profile, engine)?;
        let prove = proof_start.elapsed();
        let total = begin.elapsed();
        drop(generation);
        let verification = execution::check(&model, &receipt, opt.profile, opt.tamper)?;
        outputs.prepare(&receipt.statement, || unreachable!())?;
        outputs.publish(&receipt.receipt_bytes)?;
        report["profile"] = json!(profile_name(opt.profile));
        report["prove_ms"] = json!(ms(prove));
        report["generation_and_proof_ms"] = json!(ms(total));
        report["proved_tok_s"] = json!(opt.steps as f64 / total.as_secs_f64());
        report["verify_ms"] = json!(ms(verification));
        report["receipt_bytes"] = json!(receipt.receipt_bytes.len());
        report["statement_bytes"] = json!(receipt.statement.len());
        report["tamper_rejections"] = json!(if opt.tamper { 25 } else { 0 });
    }
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_graph_modes() {
        let opts = |s: &str| {
            parse(
                "--input gguf"
                    .split_whitespace()
                    .chain(s.split_whitespace())
                    .map(String::from),
            )
        };
        for bad in [
            "--prompt 248320",
            "--prompt 0 --tokens 0",
            "--trace layer.q8",
            "--prompt 1 --engine auto",
            "--prompt 1 --engine cpu+cpu",
            "--prompt 1 --engine cpu+cuda+vulkan",
            "--verify receipt",
            "--verify receipt --statement file --out receipt",
            "--prompt 1 --prompt 2",
            "--prompt 0 --forward-only --tamper",
        ] {
            assert!(opts(bad).is_err(), "{bad}");
        }
        let ok = opts("--prompt 9419,1814 --tokens 2 --out run.spliff --engine cuda").unwrap();
        assert_eq!(ok.prompt.unwrap(), [9419, 1814]);
        assert_eq!(ok.statement.unwrap(), PathBuf::from("run.spliff.stmt"));
        assert_eq!(ok.engine, "cuda");
        for engine in ["cpu+cuda", "cpu+vulkan", "cpu+metal"] {
            let parsed = opts(&format!("--prompt 1 --engine {engine}")).unwrap();
            assert_eq!(parsed.engine, engine);
        }
        assert_eq!(opts("--prompt 1 --engine vulkan").unwrap().engine, "vulkan");
        assert_eq!(opts("--prompt 1 --engine metal").unwrap().engine, "metal");
        assert!(opts("--verify receipt --statement file --tamper").is_ok());
    }
}
