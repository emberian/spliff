//! One fresh process per measurement. Verify saved files with the
//! b4_standalone example's single-core verification mode.
mod common;
use spliff_apps::{hashes, pq_sigs, rv64im, Result};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile};
use spliff_cpu::composite::CompositeEngine;
use spliff_cuda::CudaAmpereEngine;
use spliff_prover::{
    folded::prove_folded_standalone_with_engine, prove_b4_standalone_with_engine, FusedTableEngine,
};
use spliff_verify::VerifierKey;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

#[cfg(windows)]
fn peak_mib() -> f64 {
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(process: isize, counters: *mut usize, len: u32) -> i32;
    }
    let mut counters = [0usize; 10];
    let size = std::mem::size_of_val(&counters) as u32;
    // SAFETY: -1 denotes this process. The first two DWORDs precede
    // PeakWorkingSetSize in PROCESS_MEMORY_COUNTERS.
    assert_ne!(
        unsafe { GetProcessMemoryInfo(-1, counters.as_mut_ptr(), size) },
        0
    );
    counters[8 / size_of::<usize>()] as f64 / 1048576.
}

#[cfg(not(windows))]
fn peak_mib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))?
                .split_whitespace()
                .nth(1)?
                .parse::<f64>()
                .ok()
        })
        .map_or(f64::NAN, |n| n / 1024.)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [backend, scheme, name, count, dir] = args.as_slice() else {
        return Err("expected ENGINE SCHEME CASE COUNT OUTPUT_DIRECTORY".into());
    };
    let n = count.parse()?;
    spliff_cpu::pin_rayon_pool();
    let gpu = CudaAmpereEngine::try_new()?;
    let engine: Box<dyn FusedTableEngine> = match backend.as_str() {
        "cuda" => Box::new(gpu),
        "cpu+cuda" => {
            let mut fleet = CompositeEngine::for_host(1);
            fleet.add(gpu, Duration::from_millis(1));
            Box::new(fleet)
        }
        _ => return Err("expected cuda or cpu+cuda".into()),
    };
    let w;
    let selector = common::OneHot(n as u64);
    let (relation, statement, streams) = if name == "onehot" {
        (
            common::onehot().encode(),
            &[][..],
            vec![&selector as &dyn spliff_prover::TableInputStream],
        )
    } else {
        w = match name.as_str() {
            "rv64im" => rv64im::execute("fibonacci", n)?,
            "ml-dsa-44" => pq_sigs::batch(name, None, Some(n))?,
            "leanxmss-blake3" | "slh-dsa-64" => {
                pq_sigs::batch(name, Some(Path::new("batch")), Some(n))?
            }
            _ => hashes::batch(hashes::Hash::parse(name)?, n, false)?,
        };
        (w.srel.encode(), w.statement.as_slice(), w.streams())
    };
    let vk = VerifierKey::from_srel(SrelBundle::decode(&relation).ok_or("invalid SREL")?);
    eprintln!(
        "cores={} rows={:?} wires={:?}",
        spliff_cpu::physical_core_count(),
        streams.iter().map(|s| s.total_rows()).collect::<Vec<_>>(),
        vk.srel
            .tables
            .iter()
            .map(|t| t.num_wires)
            .collect::<Vec<_>>()
    );
    let privacy = PrivacyMode::default();
    assert_eq!(privacy, PrivacyMode::ZkStructuralZeroSkip);
    eprintln!("relation_digest={}", blake3::hash(&relation));
    let profile = TerminalProfile::ZeroAbortZk;
    let start = Instant::now();
    let proof = match scheme.as_str() {
        "b4" => {
            prove_b4_standalone_with_engine(&*engine, &vk, statement, &streams, privacy, profile)
        }
        "pm60" => prove_folded_standalone_with_engine(
            Some(&*engine),
            &vk,
            statement,
            &streams,
            privacy,
            profile,
        ),
        _ => return Err("expected b4 or pm60".into()),
    }
    .map_err(|e| format!("proving failed {e:?}"))?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let peak = peak_mib();
    let receipt = SpliffProof::from_bytes(&proof).ok_or("bad proof encoding")?;
    assert!(!receipt.needs_replay());
    assert_eq!(receipt.profile, profile);
    assert_eq!(receipt.columns, if scheme == "b4" { 5 } else { 3 });
    assert!(vk.masks_transcript(&proof));
    let verify = Instant::now();
    assert!(vk.verify_hiding(statement, &proof, profile));
    eprintln!(
        "verify_hiding=ok verify_ms={:.3} privacy={privacy:?}",
        verify.elapsed().as_secs_f64() * 1000.
    );
    assert!(vk.verify(statement, &proof));
    let mut damaged = proof.clone();
    for i in 0..25 {
        let offset = i * (proof.len() - 1) / 24;
        damaged[offset] ^= 1 << (i % 8);
        assert!(
            !vk.verify(statement, &damaged),
            "accepted bit flip at {offset}"
        );
        damaged[offset] = proof[offset];
    }
    eprintln!("tamper_rejected=25/25");
    let path = Path::new(dir);
    fs::create_dir_all(path)?;
    fs::write(path.join("relation.srel"), relation)?;
    fs::write(path.join("statement.bin"), statement)?;
    fs::write(path.join("proof.bin"), &proof)?;
    println!(
        "receipt,{name},{n},{scheme},{backend},{},{ms:.3},{peak:.3},{},{}",
        receipt.columns,
        proof.len(),
        blake3::hash(statement)
    );
    Ok(())
}
