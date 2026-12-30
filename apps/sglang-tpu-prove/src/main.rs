//! Prover and standalone verifier for the integer MoE transformer that
//! `sgl_jax_prove` serves. The protocol modules are the sparkprove app's own
//! sources; this crate adds a host/accelerator-service backend in place of
//! Metal, a portable integer GEMM, and a command line with free shapes.
#![allow(dead_code)]

#[path = "../../sparkprove-zkml/src/aligned.rs"]
mod aligned;
#[path = "../../sparkprove-zkml/src/field.rs"]
mod field;
include!(concat!(env!("OUT_DIR"), "/masks.rs"));
#[path = "../../sparkprove-zkml/src/lift.rs"]
mod lift;
#[path = "../../sparkprove-zkml/src/metal.rs"]
mod metal;
#[path = "../../sparkprove-zkml/src/storage.rs"]
mod storage;
#[path = "../../sparkprove-zkml/src/sumcheck.rs"]
mod sumcheck;
#[path = "../../sparkprove-zkml/src/tables.rs"]
mod tables;
#[path = "../../sparkprove-zkml/src/terminal.rs"]
mod terminal;
#[cfg(test)]
#[path = "../../sparkprove-zkml/src/privacy.rs"]
mod privacy;
// App-specific extensions live in the build directory.
include!(concat!(env!("OUT_DIR"), "/modules.rs"));
#[path = "../../sparkprove-zkml/src/moe_transformer.rs"]
mod moe_transformer;
#[path = "../../sparkprove-zkml/src/positive_cone.rs"]
mod positive_cone;
#[path = "../../sparkprove-zkml/src/freivalds_zk.rs"]
mod freivalds_zk;
#[path = "../../sparkprove-zkml/src/contract.rs"]
mod contract;
mod routed;
mod verifier;
mod backend;
mod qwen4;
mod qwen4_full;
#[path = "qwen4/circuit.rs"]
mod q4_circuit;
#[path = "qwen4/proof.rs"]
mod q4_proof;
#[path = "qwen4/adjoint.rs"]
mod q4_adjoint;
#[path = "qwen4/choice_template.rs"]
mod q4_choice_template;
#[path = "qwen4/choice_adjoint.rs"]
mod q4_choice_adjoint;
use qwen4_wasm_verify::descriptor;
#[path = "kernels_portable.rs"]
mod kernels;

use moe_transformer::{run, Model, Shape};
use positive_cone::Mode;
use protocol::{prove, request, verify, Offline};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
    time::Instant,
};
use transcript::ProverOptions;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn millis(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn read_file(path: &str, max: usize) -> Result<Vec<u8>> {
    let mut v = vec![];
    fs::File::open(path)?
        .take(max as u64 + 1)
        .read_to_end(&mut v)?;
    if v.len() > max {
        return Err("oversize input".into());
    }
    Ok(v)
}
fn save(p: &Path, v: &[u8]) -> Result<usize> {
    let mut f = fs::File::create_new(p)?;
    f.write_all(v)?;
    f.sync_all()?;
    drop(f);
    let n = fs::metadata(p)?.len() as usize;
    if v.len() != n {
        return Err("short write".into());
    }
    Ok(n)
}

/// Two signed nibbles per byte, low first, matrices in layout order.
fn nibbles(m: &Model) -> Vec<u8> {
    m.mats
        .iter()
        .flat_map(|a| {
            a.w.chunks_exact(2)
                .map(|p| (p[0] as u8 & 15) | ((p[1] as u8) << 4))
        })
        .collect()
}
fn load(m: &mut Model, packed: &[u8]) -> Result<()> {
    let mut r = packed.iter();
    for mat in &mut m.mats {
        mat.w = Vec::with_capacity(mat.width * mat.rows);
        for _ in 0..mat.width * mat.rows / 2 {
            let &x = r.next().ok_or("short weight file")?;
            mat.w.extend([(x << 4) as i8 >> 4, x as i8 >> 4]);
        }
    }
    if r.next().is_some() {
        return Err("trailing weights".into());
    }
    Ok(())
}
fn ids(csv: &str, vocab: usize) -> Result<Vec<usize>> {
    let p = csv
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if p.is_empty() || p.len() > 128 || p.iter().any(|&i| i >= vocab) {
        return Err("invalid prompt".into());
    }
    Ok(p)
}
fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Native integer inference on a weight file, timed without any proving state.
fn infer(shape: &str, weights: &str, prompt: &str, steps: usize, repeats: usize) -> Result<()> {
    let sh = Shape::parse(shape).ok_or("shape")?;
    let mut m = Model::new(sh, None);
    load(&mut m, &fs::read(weights)?)?;
    let p = ids(prompt, sh.vocab)?;
    let reference = run(&m, &p, steps, Mode::Native, None).0;
    let times = (0..repeats.max(1))
        .map(|_| {
            let a = Instant::now();
            let out = run(&m, &p, steps, Mode::Native, None).0;
            assert_eq!(out, reference);
            millis(a)
        })
        .collect();
    println!("output={reference:?} native_ms={:.4}", median(times));
    Ok(())
}

/// One measured prove of a seeded synthetic model: offline commitment, host
/// native inference, online proof. Writes `model`, `weights.int4`, `request`
/// and `proof.bin` into a new directory and prints one JSON line.
fn bench(shape: &str, seed: u8, len: usize, steps: usize, dir: &Path, options: ProverOptions) -> Result<()> {
    let _lock = std::env::var_os("BENCH_LOCK_FD")
        .is_none()
        .then(aligned::BenchFlockGuard::acquire);
    let sh = Shape::parse(shape).ok_or("shape")?;
    if !(1..=128).contains(&len) || !(1..=16).contains(&steps) || len + steps > 129 {
        return Err("invalid prompt or decode length".into());
    }
    fs::create_dir(dir)?;
    let m = Model::new(sh, Some([seed; 32]));
    let weights: usize = m.mats.iter().map(|a| a.rows * a.width).sum();
    save(&dir.join("weights.int4"), &nibbles(&m))?;
    let start = Instant::now();
    let off = Offline::new(&m, options.constant_time_zk);
    let offline_ms = millis(start);
    let model_bytes = save(&dir.join("model"), &off.bytes(&m))?;
    let p: Vec<_> = (1..=len)
        .map(|i| ((2654435761usize * i) >> 7) % sh.vocab)
        .collect();
    let reference = run(&m, &p, steps, Mode::Native, None).0;
    let native_ms = median(
        (0..5)
            .map(|_| {
                let a = Instant::now();
                assert_eq!(run(&m, &p, steps, Mode::Native, None).0, reference);
                millis(a)
            })
            .collect(),
    );
    let a = Instant::now();
    let (o, proof) = prove(&m, &off, &p, steps, options)?;
    let prove_ms = millis(a);
    assert_eq!(o, reference);
    let proof_bytes = save(&dir.join("proof.bin"), &proof)?;
    let request_bytes = save(&dir.join("request"), &request(&p, &o))?;
    let csv = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    println!(
        concat!(
            "{{\"layers\":{},\"d\":{},\"heads\":{},\"groups\":{},\"experts\":{},\"top_k\":{},\"vocab\":{},",
            "\"weights\":{},\"weight_bits\":{},\"prompt_len\":{},\"steps\":{},\"prompt\":[{}],\"output\":[{}],",
            "\"offline_ms\":{:.3},\"host_native_ms\":{:.4},\"prove_ms\":{:.3},",
            "\"model_bytes\":{},\"request_bytes\":{},\"proof_bytes\":{},\"constant_time_zk\":{},\"kernels\":{}}}"
        ),
        sh.layers,
        sh.d,
        sh.heads,
        sh.groups,
        sh.experts,
        sh.k,
        sh.vocab,
        weights,
        m.h * m.k,
        len,
        steps,
        csv(&p),
        csv(&o),
        offline_ms,
        native_ms,
        prove_ms,
        model_bytes,
        request_bytes,
        proof_bytes,
        options.constant_time_zk,
        backend::report()
    );
    Ok(())
}

fn cli() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let constant_time_zk = args.first().is_some_and(|s| s == "--constant-time-zk");
    if constant_time_zk {
        args.remove(0);
    }
    let options = ProverOptions {
        constant_time_zk,
        report_skips: std::env::var_os("SPLIFF_REPORT_SKIPS").is_some(),
    };
    const Q4_PROVE: &str = concat!("qwen4", "-prove");
    const USAGE: &str = concat!(
        "sglang_tpu_prove qwen4-commit --fixture PRIVATE_TENSORS NEW_KEY_DIR\n",
        "sglang_tpu_prove qwen4", "-prove PRIVATE_TENSORS KEY_DIR REQUEST PROOF\n",
        "sglang_tpu_prove verify-qwen4 MODEL REQUEST PROOF\n",
        "SHAPE is small, matched, or layers,d,heads,groups,experts,top_k,vocab\n",
        "sglang_tpu_prove [--constant-time-zk] setup SHAPE {random|INT4_FILE} NEW_DIR\n",
        "sglang_tpu_prove qwen4-check-choices [PRIVATE_WITNESS] < PRIVATE_SCORES\n",
        "sglang_tpu_prove qwen4-commit-trace [--cpu] PRIVATE_TRACE NEW_KEY_DIR\n",
        "sglang_tpu_prove qwen4-check-bridge PRIVATE_TENSORS KEY_DIR PRIVATE_TRACE REQUEST\n",
        "sglang_tpu_prove qwen4-check-reduction PRIVATE_TENSORS KEY_DIR PRIVATE_TRACE REQUEST\n",
        "sglang_tpu_prove qwen4-check-choice-reduction MODEL PRIVATE_TRACE REQUEST\n",
        "sglang_tpu_prove qwen4-check-products PRIVATE_TENSORS KEY_DIR PRIVATE_TRACE REQUEST\n",
        "sglang_tpu_prove qwen4-check-wiring PRIVATE_TENSORS PRIVATE_TRACE REQUEST\n",
        "sglang_tpu_prove qwen4-check-fold PRIVATE_TENSORS KEY_DIR PRIVATE_TRACE REQUEST\n",
        "sglang_tpu_prove qwen4-check-bitness PRIVATE_TENSORS MODEL REQUEST\n",
        "sglang_tpu_prove qwen4-layout [--trace]\n",
        "sglang_tpu_prove qwen4-components MODEL REQUEST [--wiring]\n",
        "sglang_tpu_prove qwen4-commit [--cpu] PRIVATE_TENSORS NEW_KEY_DIR\n",
        "sglang_tpu_prove qwen4-check-opening PRIVATE_TENSORS KEY_DIR\n",
        "sglang_tpu_prove [--constant-time-zk] prove KEY_DIR PROMPT_CSV STEPS NEW_DIR\n",
        "sglang_tpu_prove verify MODEL REQUEST PROOF\n",
        "sglang_tpu_prove infer SHAPE INT4_FILE PROMPT_CSV STEPS REPEATS\n",
        "sglang_tpu_prove [--constant-time-zk] bench SHAPE SEED_BYTE PROMPT_LEN STEPS NEW_DIR",
    );
    let stats = std::env::var_os("SPLIFF_KERNEL_STATS").is_some();
    match args.first().map(String::as_str) {
        Some("qwen4-check-choices") if args.len() == 1 || args.len() == 2 => {
            qwen4::choices::audit(std::io::stdin().lock(), args.get(1).map(Path::new))?
        }
        Some("qwen4-check-wiring") if args.len() == 4 && !constant_time_zk => {
            qwen4::check_wiring(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]))?
        }
        Some("qwen4-commit-trace" | "qwen4-commit")
            if !constant_time_zk && (args.len() == 3 || args.len() == 4 && args[1] == "--cpu") =>
        {
            let offset = args.len() - 2;
            if offset == 2 {
                if std::env::var_os("SPLIFF_KERNEL_SERVICE").is_some() {
                    return Err("--cpu requires SPLIFF_KERNEL_SERVICE to be unset".into());
                }
            } else {
                backend::require_gpu_commit()?;
            }
            let src = Path::new(&args[offset]);
            let dest = Path::new(&args[offset + 1]);
            if args[0] == "qwen4-commit-trace" {
                qwen4::commit_trace(src, dest)?
            } else {
                qwen4::setup(src, dest)?
            }
        }
        Some("qwen4-check-choice-reduction") if args.len() == 4 && !constant_time_zk => {
            qwen4::choice_reduction::audit(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
            )?
        }
        Some("qwen4-check-products") if args.len() == 5 && !constant_time_zk => {
            qwen4::products::audit(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
            )?
        }
        Some("qwen4-check-fold" | "qwen4-check-reduction" | "qwen4-check-bridge")
            if args.len() == 5 && !constant_time_zk =>
        {
            qwen4::folding::audit(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
                match args[0].as_str() {
                    "qwen4-check-fold" => qwen4::folding::Audit::Fold,
                    "qwen4-check-bridge" => qwen4::folding::Audit::Bridge,
                    _ => qwen4::folding::Audit::Joint,
                },
            )?
        }
        Some("qwen4-check-bitness") if args.len() == 4 && !constant_time_zk => {
            qwen4::bitness::audit(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
            )?
        }
        Some("qwen4-components")
            if args.len() == 3 || args.len() == 4 && args[3] == "--wiring" =>
        {
            let prepared = qwen4_wasm_verify::prepare_verifier(&read_file(&args[1], 14404)?)
                .filter(|m| m.shared)
                .ok_or("invalid Q4TEXT02 model")?;
            let request = read_file(&args[2], 272)?;
            let ids = qwen4_wasm_verify::parse_request(&request).ok_or("invalid request")?;
            if args.len() == 4 {
                let run = || qwen4_full::wiring::component(&prepared.geometry, &request);
                let expected = run();
                let mut times = Vec::new();
                for i in 0..41 {
                    let start = Instant::now();
                    let got = std::hint::black_box(run());
                    let elapsed = millis(start);
                    if got != expected {
                        return Err("inconsistent input transpose".into());
                    }
                    if i >= 10 {
                        times.push(elapsed);
                    }
                }
                times.sort_by(f64::total_cmp);
                println!("{{\"digest\":\"{}\",\"wiring_median_ms\":{:.4},\"samples\":31}}",
                    blake3::Hash::from(expected), times[15]);
                return Ok(());
            }
            let router = q4_choice_template::template();
            let digest = q4_adjoint::component_digest(&prepared.geometry, &router, &ids);
            println!("{}", blake3::Hash::from(digest));
        }
        Some("qwen4-layout") if args.len() == 2 && args[1] == "--trace" => qwen4::describe_trace(),
        Some("qwen4-layout") if args.len() == 1 => qwen4::describe(),
        Some("qwen4-commit") if args.len() == 4 && args[1] == "--fixture" && !constant_time_zk => {
            qwen4::packet::setup(Path::new(&args[2]), Path::new(&args[3]))?
        }
        Some(Q4_PROVE) if args.len() == 5 && !constant_time_zk => {
            qwen4::packet::prove(
                Path::new(&args[1]),
                Path::new(&args[2]),
                &args[3],
                Path::new(&args[4]),
            )?
        }
        Some("verify-qwen4") if args.len() == 4 => {
            let start = Instant::now();
            let model = read_file(&args[1], 14404)?;
            let request = read_file(&args[2], 272)?;
            let proof = read_file(&args[3], q4_proof::MAX_PROOF)?;
            qwen4::packet::verify(&model, &request, proof)?;
            println!("ACCEPT layers=2 cpu_wall_ms={:.3}", millis(start));
            return Ok(());
        }
        Some("qwen4-check-opening") if args.len() == 3 && !constant_time_zk => {
            qwen4::check_opening(Path::new(&args[1]), Path::new(&args[2]))?
        }
        Some("setup") if args.len() == 4 => {
            storage::setup(&args[1], &args[2], Path::new(&args[3]), constant_time_zk)?
        }
        Some("prove") if args.len() == 5 => {
            let start = Instant::now();
            storage::online(
                Path::new(&args[1]),
                &args[2],
                args[3].parse()?,
                Path::new(&args[4]),
                options,
            )?;
            println!("prove_wall_ms={:.3}", millis(start));
        }
        Some("verify") if args.len() == 4 => {
            let start = Instant::now();
            let model = read_file(&args[1], 65536)?;
            let req = read_file(&args[2], 1024)?;
            let proof = read_file(&args[3], 4 << 20)?;
            verify(&model, &req, proof)?;
            println!("ACCEPT cpu_wall_ms={:.3}", millis(start));
            return Ok(());
        }
        Some("infer") if args.len() == 6 => {
            return infer(&args[1], &args[2], &args[3], args[4].parse()?, args[5].parse()?)
        }
        Some("bench") if args.len() == 6 => bench(
            &args[1],
            args[2].parse()?,
            args[3].parse()?,
            args[4].parse()?,
            Path::new(&args[5]),
            options,
        )?,
        _ => return Err(USAGE.into()),
    }
    if stats {
        eprintln!("kernels={}", backend::report());
    }
    Ok(())
}

fn main() {
    if let Err(e) = cli() {
        eprintln!("REJECT {e}");
        std::process::exit(1);
    }
}
