use native_int4_pm60::{model::Scope, online, setup, terminal::Verifier, Result};
use std::{fs, io::Write, os::unix::fs::OpenOptionsExt, path::Path, time::Instant};

fn rss() -> i64 {
    unsafe {
        let mut r: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut r) != 0 {
            return -1;
        }
        (r.ru_maxrss as i64) * if cfg!(target_os = "macos") { 1 } else { 1024 }
    }
}
fn save(path: &Path, v: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    f.write_all(v)?;
    f.sync_all()?;
    Ok(())
}
fn scope(name: &str) -> Result<Scope> {
    match name {
        "full" => Ok(Scope::Full),
        "layer31" => Ok(Scope::Layer31),
        _ => Err("scope must be full or layer31".into()),
    }
}

fn run_setup(args: &[String]) -> Result<()> {
    let s = scope(&args[1])?;
    let counts = setup::counts(s);
    let dest = Path::new(&args[3]);
    if dest.try_exists()? {
        return Err("key directory already exists".into());
    }
    let start = Instant::now();
    let index = setup::run(s, Path::new(&args[2]))?;
    let model = index.model();
    let public = model.encode();
    fs::create_dir(dest)?;
    save(&dest.join("index"), &index.encode())?;
    save(&dest.join("model"), &public)?;
    let seconds = start.elapsed().as_secs_f64();
    let stats = serde_json::json!({
        "scope":args[1], "seconds":seconds, "peak_rss_bytes":rss(),
        "threads":rayon::current_num_threads(), "input_bytes":counts.bytes,
        "blocks":counts.blocks, "blocks_per_s":counts.blocks as f64/seconds,
        "mib_per_s":counts.bytes as f64/1048576./seconds,
        "model_bytes":public.len(), "model_root":blake3::Hash::from(model.root).to_string()
    });
    println!("{stats}");
    Ok(())
}

fn run_online(args: &[String]) -> Result<()> {
    let public = match args[1].as_str() {
        "public" => true,
        "masked" => false,
        _ => return Err("mode must be public or masked".into()),
    };
    let req = fs::read(&args[4])?;
    let dest = Path::new(&args[5]);
    let start = Instant::now();
    let (index, model) = online::load(Path::new(&args[3]))?;
    let w = online::run(
        &index,
        &model,
        Path::new(&args[2]),
        &req,
        args.get(6).map(Path::new),
    )?;
    let (_, active) = model.scheduled(&w.schedule)?;
    let layers = model.scope.layers();
    let v = Verifier::new(model);
    let audit_s = start.elapsed().as_secs_f64();
    if args[0] == "replay" {
        let salt = fs::read(dest.join("private"))?
            .try_into()
            .map_err(|_| "private salt length")?;
        if public && fs::read(dest.join("schedule"))? != w.schedule {
            return Err("published schedule mismatch".into());
        }
        v.replay(
            &req,
            &w.schedule,
            public,
            &w.bytes,
            &salt,
            &fs::read(dest.join("receipt"))?,
        )?;
        println!("private replay passed");
        return Ok(());
    }
    let (proof, salt) = v.open(&req, &w.schedule, public, &w.bytes)?;
    let elapsed = start.elapsed().as_secs_f64();
    if !v.check(&req, public.then_some(&w.schedule), &proof) {
        return Err("self verification".into());
    }
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new().mode(0o700).create(dest)?;
    save(&dest.join("private"), &salt)?;
    save(&dest.join("receipt"), &proof)?;
    if public {
        save(&dest.join("schedule"), &w.schedule)?
    }
    let stats = serde_json::json!({
        "mode":args[1], "layers":layers, "positions":64, "router_rows":layers*64,
        "distinct_experts":active, "weight_bytes_read":w.weight_bytes,
        "checked_matrices":w.matrices, "online_bytes":w.bytes.len(),
        "replay_checks_s":audit_s, "total_open_s":elapsed,
        "peak_rss_bytes":rss(), "receipt_bytes":proof.len(),
        "schedule_bytes":if public{w.schedule.len()}else{0}
    });
    println!("{stats}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("layout") if args.len() == 2 => {
            for p in scope(&args[1])?.parts() {
                println!("{}\t{}", p.bytes, p.name)
            }
            Ok(())
        }
        Some("counts") if args.len() == 2 => {
            let c = setup::counts(scope(&args[1])?);
            let stats = serde_json::json!({
                "bytes":c.bytes, "blocks":c.blocks, "w4_blocks":c.w4,
                "byte_blocks":c.w8, "legacy_blocks":c.old
            });
            println!("{stats}");
            Ok(())
        }
        Some("setup") if args.len() == 4 => run_setup(&args),
        Some("open" | "replay") if (6..=7).contains(&args.len()) => run_online(&args),
        _ => Err(concat!(
            "usage: q4-native layout|counts SCOPE | setup SCOPE DIRECTORY|BLOB|- KEYDIR",
            " | open|replay MODE WEIGHTS KEYDIR REQ DEST [PROJECTIONS]"
        )
        .into()),
    }
}
