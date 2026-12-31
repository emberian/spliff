//! Streaming benchmark. Both readers take only public inputs and receipt bytes.
use sha2::{Digest, Sha256};
#[cfg(not(target_arch = "wasm32"))]
use spliff_apps::Result;
#[cfg(not(target_arch = "wasm32"))]
use std::{fs, path::Path, time::Instant};

use spliff_apps::co_inference::{verify_co_inference, ModelCommitment};
use spliff_core::TerminalProfile;
const PROFILE: TerminalProfile = TerminalProfile::CompactZk;

fn check(key: &ModelCommitment, statement: &[u8], receipt: &[u8]) -> bool {
    verify_co_inference(key, statement, receipt, PROFILE)
}

fn prepare(bytes: &[u8]) -> Option<ModelCommitment> {
    // Fixed before benchmarking, from the independently checked GGUF bank.
    let hash = format!("{:x}", Sha256::digest(bytes));
    if hash != "1f29d46f561c91a90322fecc55f96fc76979c5b7a376a2bce4f640723a9e6496" {
        return None;
    }
    ModelCommitment::from_bytes(bytes).ok()
}

#[cfg(not(target_arch = "wasm32"))]
fn bank(root: &Path) -> Result<spliff_apps::co_inference::Checkpoint> {
    use spliff_apps::co_inference::{Checkpoint, PrecommittedWeightBank};
    let bank = Checkpoint::unsloth(root)?;
    let mut h = Sha256::new();
    for w in bank.weights() {
        h.update(w.to_le_bytes());
    }
    assert_eq!(
        format!("{:x}", h.finalize()),
        "4f97a271e104c411aaf2f8cedf9120ff4b774952d361eb4df5f939cd92990d4f"
    );
    assert!(prepare(&bank.model_vk().to_bytes()).is_some());
    Ok(bank)
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use std::cell::RefCell;

    thread_local! {
        static KEY: RefCell<Option<super::ModelCommitment>> = const { RefCell::new(None) };
        static DATA: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    #[no_mangle]
    pub extern "C" fn input(n: usize) -> *mut u8 {
        DATA.with_borrow_mut(|v| {
            v.resize(n, 0);
            v.as_mut_ptr()
        })
    }

    #[no_mangle]
    pub extern "C" fn init_key() -> bool {
        let key = DATA.with_borrow(|v| super::prepare(v));
        let ok = key.is_some();
        KEY.set(key);
        ok
    }

    #[no_mangle]
    pub extern "C" fn verify(n: usize) -> bool {
        KEY.with_borrow(|k| {
            k.as_ref().is_some_and(|key| {
                DATA.with_borrow(|v| {
                    v.split_at_checked(n)
                        .is_some_and(|(s, p)| super::check(key, s, p))
                })
            })
        })
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn verify(dir: &Path) -> Result<()> {
    let key = prepare(&fs::read(dir.join("public.bin"))?).ok_or("unexpected model key")?;
    let mut statement = fs::read(dir.join("statement.bin"))?;
    let mut receipt = fs::read(dir.join("receipt.bin"))?;
    assert!(check(&key, &statement, &receipt));
    let last = statement.len() - 1;
    statement[last] ^= 1;
    assert!(!check(&key, &statement, &receipt));
    statement[last] ^= 1;
    let mut times = [0.; 7];
    for ms in &mut times {
        let start = Instant::now();
        let ok = check(&key, &statement, &receipt);
        *ms = start.elapsed().as_secs_f64() * 1000.;
        assert!(ok);
    }
    let mut rejected = 0;
    for i in 0..25 {
        let at = i * (receipt.len() - 1) / 24;
        receipt[at] ^= 1 << (i % 8);
        assert!(!check(&key, &statement, &receipt), "accepted mutation {i}");
        receipt[at] ^= 1 << (i % 8);
        rejected += 1;
    }
    assert!(check(&key, &statement, &receipt));
    println!(
        "{}",
        serde_json::json!({ "times": times, "rejected": rejected })
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn kib(field: &str) -> Result<usize> {
    let status = fs::read_to_string("/proc/self/status")?;
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix(field))
        .and_then(|s| s.split_whitespace().next())
        .ok_or("missing RSS metric")?;
    Ok(value.parse()?)
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, root, n, dir] if cmd == "prove" => prove(Path::new(root), n.parse()?, Path::new(dir)),
        [cmd, dir] if cmd == "verify" => verify(Path::new(dir)),
        _ => Err("expected prove ROOT TOKENS DIR or verify DIR".into()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn prove(root: &Path, tokens: usize, dir: &Path) -> Result<()> {
    use spliff_apps::co_inference::{
        CoInferenceSession, PrecommittedWeightBank, EPOCH_SIZE, VOCAB,
    };
    use spliff_core::SpliffProof;
    use std::time::Duration;

    assert!([1, 64, 256, 1024, 4096].contains(&tokens));
    assert_eq!(EPOCH_SIZE, 1024);
    let bank = bank(root)?;
    let key = bank.model_vk();
    let ms = |d: Duration| d.as_secs_f64() * 1000.;
    let base_kib = kib("VmRSS:")?;
    // Discard earlier peaks from model loading. Only reset this process's HWM.
    fs::write("/proc/self/clear_refs", "5")?;
    let start = Instant::now();
    let mut session = CoInferenceSession::new(&bank, PROFILE)?;
    let new_ms = ms(start.elapsed());
    let buffer = session.buffer_bytes();
    let mut sidecar = Duration::ZERO;
    let mut folds = Vec::with_capacity(tokens / EPOCH_SIZE);
    for i in 0..tokens {
        let step = bank.step((i % VOCAB) as u8)?;
        let start = Instant::now();
        session.push_token(step)?;
        sidecar += start.elapsed();
        if (i + 1) % EPOCH_SIZE == 0 {
            let epoch = session.last_epoch().ok_or("missing full epoch")?;
            assert_eq!(epoch.index, folds.len());
            assert_eq!(epoch.tokens, EPOCH_SIZE);
            assert_eq!(epoch.buffer_bytes, buffer);
            folds.push(ms(epoch.elapsed));
        }
    }
    // Time a partial fold separately so seal always starts with a closed log.
    let mut partial_ms = 0.;
    if tokens % EPOCH_SIZE != 0 {
        let start = Instant::now();
        let epoch = session.flush_epoch()?;
        sidecar += start.elapsed();
        assert_eq!(epoch.tokens, tokens % EPOCH_SIZE);
        assert_eq!(epoch.buffer_bytes, buffer);
        partial_ms = ms(epoch.elapsed);
    }
    assert_eq!(session.sealed_tokens(), tokens);
    assert_eq!(session.buffer_bytes(), buffer);
    let peak_kib = kib("VmHWM:")?;
    let start = Instant::now();
    let sealed = session.seal(&bank, PROFILE)?;
    let seal_ms = ms(start.elapsed());
    let end_kib = kib("VmHWM:")?;
    let proof = SpliffProof::from_bytes(&sealed.receipt_bytes).ok_or("invalid receipt")?;
    assert!(!proof.needs_replay());
    assert_eq!(proof.columns, 1);
    assert_eq!(proof.tables.len(), 1);
    assert_eq!(proof.tables[0].active_rows, tokens as u64);
    assert_eq!(
        proof.tables[0].num_panels as usize,
        tokens.div_ceil(EPOCH_SIZE)
    );
    assert_eq!(proof.profile, PROFILE);
    assert!(check(key, &sealed.statement, &sealed.receipt_bytes));
    fs::write(dir.join("public.bin"), key.to_bytes())?;
    fs::write(dir.join("statement.bin"), &sealed.statement)?;
    fs::write(dir.join("receipt.bin"), &sealed.receipt_bytes)?;
    println!(
        "{}",
        serde_json::json!({
            "tokens": tokens, "new_ms": new_ms, "sidecar_ms": ms(sidecar),
            "folds_ms": folds, "partial_ms": partial_ms, "buffer_bytes": buffer,
            "peak_kib": peak_kib, "base_kib": base_kib, "end_kib": end_kib, "seal_ms": seal_ms
        })
    );
    Ok(())
}
