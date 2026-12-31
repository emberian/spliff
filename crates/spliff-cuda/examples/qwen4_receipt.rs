//! Feed CUDA traces to the linked Qwen4 projection proof, or verify the
//! resulting statement and receipt in a separate process without a GPU.
use spliff_apps::{
    co_inference::qwen4::{self, Matrices, Token},
    Result,
};
use spliff_core::TerminalProfile;
use spliff_cuda::{CudaAmpereEngine, IntegerMoe};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    time::Instant,
};

struct Cache(PathBuf);
impl Matrices for Cache {
    fn load(&self, layer: usize, expert: usize) -> Result<Vec<i8>> {
        const ROUTER: usize = 2048 * 256;
        const EXPERT: usize = 3 * 2048 * 512;
        if layer >= 40 || expert > qwen4::ROUTER {
            return Err("invalid matrix address".into());
        }
        let (base, len) = if expert == qwen4::ROUTER {
            (0, ROUTER)
        } else {
            (ROUTER + expert * EXPERT, EXPERT)
        };
        let offset = layer as u64 * (ROUTER + 257 * EXPERT) as u64 + base as u64;
        let mut f = File::open(&self.0)?;
        f.seek(SeekFrom::Start(offset))?;
        let mut matrix = vec![0i8; len];
        // SAFETY: signed and unsigned bytes have identical layout.
        f.read_exact(unsafe { std::slice::from_raw_parts_mut(matrix.as_mut_ptr().cast(), len) })?;
        Ok(matrix)
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let action = args
        .next()
        .ok_or("expected layout, prove, sweep, verify or audit")?;
    if action == "layout" {
        for t in [1, 64, 256, 1024, 4096] {
            println!("{t} {:?}", qwen4::check_receipt_layout(t));
        }
        return Ok(());
    }
    let bank = Cache(args.next().ok_or("expected integer cache")?.into());
    let dir = PathBuf::from(args.next().ok_or("expected receipt directory")?);
    let profile = TerminalProfile::CompactZk;
    if action == "prove" || action == "sweep" {
        let n: usize = args.next().ok_or("expected token count")?.parse()?;
        if !(1..=4096).contains(&n) {
            return Err("expected 1 to 4096 tokens".into());
        }
        qwen4::check_receipt_layout(n)?;
        let mut input = vec![0u8; n * 2048];
        blake3::Hasher::new_derive_key("spliff/qwen4/inputs/v1")
            .finalize_xof()
            .fill(&mut input);
        let tokens: Vec<_> = (0..n)
            .map(|i| Token {
                sequence: 0,
                position: i as u64,
                id: i as u32,
            })
            .collect();
        let input: Vec<_> = input.into_iter().map(|b| b as i8).collect();
        let mut model = Some(IntegerMoe::load(File::open(&bank.0)?)?);
        let engine = CudaAmpereEngine::try_new()?;
        let last = if action == "sweep" { 5 } else { 0 };
        for trial in 0..=last {
            let begin = Instant::now();
            let session = model.as_mut().unwrap().capture(&input, &tokens)?;
            let capture_ms = begin.elapsed().as_secs_f64() * 1e3;
            if last == 0 {
                // A single large opening can reuse the entire device.
                drop(model.take());
            }
            let start = Instant::now();
            let result = session.seal_with_engine(&bank, profile, Some(&engine))?;
            let seal_ms = start.elapsed().as_secs_f64() * 1e3;
            let wall_ms = begin.elapsed().as_secs_f64() * 1e3;
            println!(
                "trial={trial} capture_ms={capture_ms:.3} seal_with_self_check_ms={seal_ms:.3} wall_ms={wall_ms:.3} bytes={}",
                result.receipt_bytes.len()
            );
            if trial == last {
                fs::create_dir(&dir)?;
                fs::write(dir.join("statement"), result.statement)?;
                fs::write(dir.join("proof"), result.receipt_bytes)?;
            }
        }
    } else {
        let statement = fs::read(dir.join("statement"))?;
        let proof = fs::read(dir.join("proof"))?;
        if action == "audit" {
            qwen4::audit(&bank, &statement, &proof, profile)?;
            println!("rejected 25/25 flips");
        } else if action == "verify" {
            for i in 0..6 {
                let start = Instant::now();
                if !qwen4::verify(&bank, &statement, &proof, profile) {
                    return Err("receipt rejected".into());
                }
                println!(
                    "trial={i} verify_ms={:.3}",
                    start.elapsed().as_secs_f64() * 1e3
                );
            }
        } else {
            return Err("unknown action".into());
        }
    }
    Ok(())
}
