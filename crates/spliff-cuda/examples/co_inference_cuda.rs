//! Measure all 40 integer MoE blocks with optional dense B4 local checks.
//! This is a Stage-1 benchmark. No standalone opening is timed here.
use spliff_cuda::IntegerMoe;
use std::{fs::File, time::Instant};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected integer cache path")?;
    let trials: usize = args
        .next()
        .unwrap_or("5".into())
        .parse()
        .map_err(|_| "trial count")?;
    let sizes = args.next().unwrap_or("64,256,1024,4096".into());
    let modes: &[&str] = match args.next().as_deref() {
        None | Some("full") => &["full"],
        Some("y-elim") => &["y-elim"],
        Some("compare") => &["full", "y-elim"],
        _ => return Err("expected full, y-elim or compare".into()),
    };
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let start = Instant::now();
    let mut model = IntegerMoe::load(File::open(path).map_err(|e| e.to_string())?)?;
    eprintln!(
        "40 layers loaded and authenticated in {:.3}s",
        start.elapsed().as_secs_f64()
    );
    let prefix = if modes.len() > 1 { "mode," } else { "" };
    println!("{prefix}tokens,trial,wall_ms,forward_ms,stage_ms,pack_ms,b4_ms,gram_bin1_ms,fold_ms,check_ms,rw_ms,collapse_ms,stage_upload_bytes,stage_download_bytes,root");
    for s in sizes.split(',') {
        let t: usize = s.parse().map_err(|_| "token count")?;
        if !(1..=4096).contains(&t) {
            return Err("token count outside 1..4096".into());
        }
        let mut input = vec![0u8; t * 2048];
        blake3::Hasher::new_derive_key("spliff/qwen4/inputs/v1")
            .finalize_xof()
            .fill(&mut input);
        let input: Vec<_> = input.into_iter().map(|x| x as i8).collect();
        for &mode in modes {
            let reduced = mode == "y-elim";
            let prefix = if modes.len() > 1 {
                format!("{mode},")
            } else {
                String::new()
            };
            if reduced {
                model.check_y_elim_parity(&input)?;
                eprintln!("T={t} all 40 mixtures and next inputs match the full forward path");
            }
            let mut root = None;
            for trial in 0..=trials {
                let start = Instant::now();
                let x = if reduced {
                    model.rollout_y_elim(&input)?
                } else {
                    model.rollout(&input, true)?
                };
                let wall = start.elapsed().as_secs_f64() * 1000.;
                if root.replace(x.digest).is_some_and(|v| v != x.digest) {
                    return Err("unstable transcript".into());
                }
                println!("{prefix}{t},{trial},{wall:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{}",
                x.forward_ms,x.stage_ms,x.pack_ms,x.b4_ms,x.gram_bin1_ms,x.fold_ms,x.check_ms,x.rw_ms,x.collapse_ms,
                x.upload,x.download,blake3::Hash::from(x.digest));
            }
        }
    }
    Ok(())
}
