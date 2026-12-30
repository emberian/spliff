mod aligned;
mod contract;
mod field;
mod freivalds_zk;
mod gaussian;
mod kernels;
mod lift;
mod metal;
mod moe_transformer;
mod ntt;
mod outer;
mod positive_cone;
#[cfg(test)]
mod privacy;
mod protocol;
mod storage;
mod sumcheck;
mod terminal;
mod transcript;
use moe_transformer::{run, Model, Shape};
use positive_cone::Mode;
use protocol::{prove, request, verify, Offline};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
    process::Command,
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
    drop(f);
    let bytes = Command::new("stat").arg("-f%z").arg(p).output()?;
    if !bytes.status.success() {
        return Err("stat failed".into());
    }
    let n = std::str::from_utf8(&bytes.stdout)?.trim().parse()?;
    if v.len() != n {
        return Err("short write".into());
    }
    Ok(n)
}
fn bench(dir: &Path, mode: &str, options: ProverOptions) -> Result<()> {
    let _lock = std::env::var_os("BENCH_LOCK_FD")
        .is_none()
        .then(aligned::BenchFlockGuard::acquire);
    fs::create_dir(dir)?;
    if mode == "moe-scaling" {
        for sh in Shape::scaling() {
            let path = dir.join(format!("e{}", sh.experts));
            fs::create_dir(&path)?;
            bench_shape(&path, mode, sh, options)?;
        }
        return Ok(());
    }
    let sh = if mode == "demo" {
        Shape::SMALL
    } else {
        Shape::MATCH
    };
    bench_shape(dir, mode, sh, options)
}
fn bench_shape(dir: &Path, mode: &str, sh: Shape, options: ProverOptions) -> Result<()> {
    let small = mode == "demo";
    let m = Model::new(sh, Some([42; 32]));
    metal::init();
    let start = Instant::now();
    let off = Offline::new(&m, options.constant_time_zk);
    let model = dir.join("model");
    let n = save(&model, &off.bytes(&m))?;
    println!(
        "layers={} experts={} top_k={} d={} vocab={} model_bytes={n} offline_ms={:.3}",
        sh.layers,
        sh.experts,
        sh.k,
        sh.d,
        sh.vocab,
        millis(start)
    );
    let cases: &[(usize, usize)] = if small {
        &[(3, 2)]
    } else if mode == "moe-scaling" {
        &[(61, 4)]
    } else if mode == "accepted-proof" {
        &[(61, 4), (8, 1)]
    } else {
        &[(61, 4), (8, 1), (8, 4), (64, 1)]
    };
    for &(len, steps) in cases {
        let p: Vec<_> = (1..=len)
            .map(|i| ((2654435761usize * i) >> 7) % sh.vocab)
            .collect();
        let reference = run(&m, &p, steps, Mode::Native, None).0;
        let mut times = [0.; 7];
        for t in &mut times {
            let a = Instant::now();
            let out = run(&m, &p, steps, Mode::Native, None).0;
            *t = millis(a);
            assert_eq!(reference, out);
        }
        times.sort_by(f64::total_cmp);
        let native = times[3];
        println!("prompt={len} outputs={reference:?} native_ms={native:.4}");
        std::io::stdout().flush()?;
        let path = dir.join(format!("{len}-{steps}.bin"));
        let req = path.with_extension("req");
        let a = Instant::now();
        let (o, proof) = prove(&m, &off, &p, steps, options)?;
        let duration = millis(a);
        assert_eq!(o, reference);
        let size = save(&path, &proof)?;
        let pubsize = save(&req, &request(&p, &o))?;
        println!(
            "prove_ms={duration:.3} overhead={:.3}x disk_bytes={size} request_bytes={pubsize}",
            duration / native
        );
        let launch = Instant::now();
        let result = Command::new(std::env::current_exe()?)
            .arg("verify")
            .arg(&model)
            .arg(&req)
            .arg(&path)
            .env("VECLIB_MAXIMUM_THREADS", "1")
            .status()?;
        if !result.success() {
            return Err("standalone rejected".into());
        }
        println!(
            "verify_process_ms={:.3} prove_through_accept_ms={:.3}",
            millis(launch),
            millis(a)
        );
    }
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
        report_skips: false,
    };
    const USAGE: &str = concat!(
        "spark_prove_zkml [--constant-time-zk] {demo|bench|accepted-proof|moe-scaling} NEW_DIR\n",
        "spark_prove_zkml [--constant-time-zk] setup {small|matched} {random|INT4_FILE} NEW_DIR\n",
        "spark_prove_zkml [--constant-time-zk] prove MODEL_DIR PROMPT_CSV STEPS NEW_DIR\n",
        "spark_prove_zkml verify MODEL REQUEST PROOF",
    );
    match args.first().map(String::as_str) {
        Some("setup") if args.len() == 4 => {
            storage::setup(&args[1], &args[2], Path::new(&args[3]), constant_time_zk)
        }
        Some("prove") if args.len() == 5 => storage::online(
            Path::new(&args[1]),
            &args[2],
            args[3].parse()?,
            Path::new(&args[4]),
            options,
        ),
        Some("verify") if args.len() == 4 => {
            let start = Instant::now();
            let model = read_file(&args[1], 65536)?;
            let req = read_file(&args[2], 1024)?;
            let proof = read_file(&args[3], 4 << 20)?;
            verify(&model, &req, proof)?;
            println!("ACCEPT cpu_wall_ms={:.3}", millis(start));
            Ok(())
        }
        Some(cmd @ ("bench" | "demo" | "accepted-proof" | "moe-scaling")) if args.len() == 2 => {
            bench(
                Path::new(&args[1]),
                cmd,
                ProverOptions {
                    report_skips: true,
                    ..options
                },
            )
        }
        _ => Err(USAGE.into()),
    }
}
fn main() {
    if let Err(e) = cli() {
        eprintln!("REJECT {e}");
        std::process::exit(1);
    }
}
