//! One witness at a time. A saved checkpoint travels with its block
//! receipts so another process can authenticate the entire prefix.
use super::*;
use spliff_apps::pq_pickles::osaka::{Block, Mode, Scan};
use std::fs;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    first: u64,
    steps: u64,
    mode: Mode,
}

fn number(s: &str) -> Result<u64> {
    if s.is_empty() || !s.bytes().all(|x| x.is_ascii_digit()) {
        return Err("expected an unsigned decimal integer".into());
    }
    Ok(s.parse()?)
}

fn parse(s: &str) -> Result<Plan> {
    let (first, steps, mode) = if let Some((n, k)) = s.split_once('x') {
        (number(n)?, number(k)?, Mode::Repeat)
    } else if let Some((a, b)) = s.split_once("..") {
        let first = number(a)?;
        let last = number(b.strip_prefix('=').unwrap_or(b))?;
        let n = last
            .checked_sub(first)
            .and_then(|n| n.checked_add(1))
            .ok_or("invalid inclusive range")?;
        (first, n, Mode::Consecutive)
    } else {
        let mut parts = s.split(',');
        let first = number(parts.next().ok_or("empty block list")?)?;
        let mut steps = 1;
        for part in parts {
            let n = number(part)?;
            if first.checked_add(steps) != Some(n) {
                return Err(format!(
                    "nonconsecutive block {n}, use HEIGHTxN for a repeat benchmark"
                )
                .into());
            }
            steps += 1;
        }
        (first, steps, Mode::Consecutive)
    };
    if first < 256 || steps == 0 {
        return Err("need 256 ancestor headers and a positive step count".into());
    }
    Ok(Plan { first, steps, mode })
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let plan = parse(&args.next().ok_or(HELP)?)?;
    let mut profile = TerminalProfile::ZeroAbortZk;
    let mut device = None;
    let mut input = None;
    let mut receipts = None;
    let mut tip = None;
    let mut replay = None;
    let mut statement = None;
    let mut srel = None;
    let mut sample = false;
    let mut bench = false;
    while let Some(k) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value after {k}"))
        };
        match k.as_str() {
            "--input" => input = Some(PathBuf::from(value()?)),
            "--receipts" => receipts = Some(PathBuf::from(value()?)),
            "--tip" | "--out" => tip = Some(PathBuf::from(value()?)),
            "--replay" => replay = Some(PathBuf::from(value()?)),
            "--statement" => statement = Some(PathBuf::from(value()?)),
            "--srel" => srel = Some(PathBuf::from(value()?)),
            "--engine" => device = Some(value()?),
            "--profile" => profile = parse_profile(&value()?)?,
            "--sample" => sample = true,
            "--benchmark" => bench = true,
            _ => return Err(format!("unexpected osaka-chain option {k}").into()),
        }
    }
    let input = input.ok_or("supply --input ETHCAP_DIRECTORY")?;
    if sample && (replay.is_some() || receipts.is_some() || bench)
        || (sample || replay.is_some())
            && (tip.is_some() || device.is_some() || srel.is_some() || statement.is_some())
    {
        return Err(
            "use --sample with only the input, or --replay with input, profile and receipts".into(),
        );
    }
    let mut scan = Scan::new(plan.mode, profile)?;
    if receipts.is_none() {
        if let Some(path) = tip.as_ref().or(replay.as_ref()) {
            let mut name = path.as_os_str().to_owned();
            name.push(".blocks");
            receipts = Some(PathBuf::from(name));
        }
    }
    let proving = !sample && replay.is_none();
    let fleet = if proving {
        if let Some(path) = &receipts {
            fs::create_dir_all(path)?;
        }
        Some(Fleet::open(device.as_deref().unwrap_or("auto"))?)
    } else {
        None
    };
    let engine = fleet.as_ref().map(Fleet::backend);
    let repeated = plan.mode == Mode::Repeat;
    let mut seen: Option<osaka_evm::Fixture> = None;
    let mut repeat_proof = None;
    let mut gas = 0u64;
    let mut txs = 0u64;
    let mut child_bytes = 0usize;
    let mut metrics = Vec::new();
    let mut genesis = None;
    let started = Instant::now();
    for i in 0..plan.steps {
        let n = plan.first + if repeated { 0 } else { i };
        let t = Instant::now();
        let block = Block::load(n, &input).map_err(|e| format!("block {n}: {e}"))?;
        let replay_ms = t.elapsed().as_secs_f64() * 1e3;
        let f = block.fixture();
        if let Some(prev) = &seen {
            if !repeated {
                prev.check_successor(f)?;
            } else if prev != f {
                return Err("different repeat capture".into());
            }
        }
        genesis.get_or_insert_with(|| blake3::Hash::from(f.roots[1]).to_string());
        let count = block.transactions();
        let used = f.gas;
        let tables = block.witness().srel.tables.len();
        if !repeated || i == 0 {
            gas = gas.checked_add(used).ok_or("gas overflow")?;
            txs = txs.checked_add(count).ok_or("transaction count overflow")?;
        }
        seen = Some(f.clone());
        if !bench {
            println!(
                "#{n}  {count} transactions  {used} gas  {tables} tables  replay {replay_ms:.1} ms"
            );
        }
        if sample {
            continue;
        }
        let path = receipts.as_ref().map(|d| d.join(format!("{n}.splf")));
        let mut prove_ms = None;
        let bytes = if let Some(proof) = repeat_proof.take() {
            proof
        } else if let Some(path) = path.as_ref().filter(|p| !proving || p.exists()) {
            fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?
        } else {
            let backend = engine.ok_or("missing block receipt")?;
            let w = block.witness();
            let t = Instant::now();
            let b = try_prove_relation_with_profile(
                backend,
                &w.srel,
                &w.statement,
                &w.streams(),
                PrivacyMode::ZkConstantTime,
                profile,
            )
            .map_err(|e| format!("block {n} proving failed ({e:?})"))?;
            prove_ms = Some(t.elapsed().as_secs_f64() * 1e3);
            b
        };
        let t = Instant::now();
        let checked = block.verify(&bytes, profile)?;
        let verify_ms = t.elapsed().as_secs_f64() * 1e3;
        if prove_ms.is_some() {
            if let Some(path) = path {
                save(path, &bytes)?;
            }
        }
        if !repeated || i == 0 {
            child_bytes += bytes.len();
        }
        let t = Instant::now();
        let norm = scan.extend(checked, engine)?;
        let fold_ms = t.elapsed().as_secs_f64() * 1e3;
        if bench {
            let opened = scan.checkpoint_opening();
            metrics.push(serde_json::json!({
                "height":n, "tables":tables, "transactions":count, "gas":used,
                "replay_ms":replay_ms, "prove_ms":prove_ms, "child_bytes":bytes.len(),
                "verify_child_ms":verify_ms, "scan_step_ms":fold_ms,
                "reset_norm_sq":norm.norm_sq.to_string(), "reset_bound_sq":norm.bound_sq.to_string(),
                "reset_max_abs":norm.max_abs, "checkpoint_bytes":scan.proof().map(<[u8]>::len),
                "response_norm_sq":opened.as_ref().map(|o| o.norm_sq.to_string()),
                "response_bound_sq":opened.as_ref().map(|o| o.bound_sq.to_string()),
            }));
        } else {
            let source =
                prove_ms.map_or_else(|| "reused".to_owned(), |v| format!("proved in {v:.1} ms"));
            println!(
                "  {} B child {source}, verified in {verify_ms:.1} ms, scan step {fold_ms:.1} ms",
                bytes.len()
            );
        }
        if repeated {
            repeat_proof = Some(bytes);
        }
    }
    let last = seen.ok_or("empty chain")?;
    let tip_hash = blake3::Hash::from(last.roots[1]);
    let root = blake3::Hash::from(last.roots[2]);
    let label = if repeated {
        "repeat benchmark"
    } else {
        "consecutive mainnet blocks"
    };
    if !bench {
        println!(
            "{} {label} · {txs} distinct-block transactions · {gas} gas",
            plan.steps
        );
        println!(
            "  first 0x{}\n  tip   0x{tip_hash}\n  state 0x{root}",
            genesis.as_deref().unwrap_or_default()
        );
    }
    if sample {
        println!("Replay and continuity checks passed. No proofs requested.");
        return Ok(());
    }
    let frame = match replay {
        Some(path) => fs::read(path)?,
        None => scan.frame()?,
    };
    if !scan.check_checkpoint(&frame) {
        return Err("checkpoint rejected".into());
    }
    let total_ms = started.elapsed().as_secs_f64() * 1e3;
    let trials = if bench { 51 } else { 1 };
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        if !scan.check_checkpoint(&frame) {
            return Err("checkpoint rejected".into());
        }
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let us = times[trials / 2];
    let expected = scan.statement().ok_or("missing scan statement")?;
    if let Some(path) = tip {
        save(path, &frame)?;
    }
    if let Some(path) = srel {
        save(path, &scan.relation().encode())?;
    }
    if let Some(path) = statement {
        save(path, expected)?;
    }
    if bench {
        println!(
            "{}",
            serde_json::json!({
                "mode":label,"steps":metrics,"transactions":txs,"gas":gas,"first_hash":genesis,
                "tip_hash":tip_hash.to_string(),"tip_state_root":root.to_string(),
                "child_profile":profile_name(profile),"engine":engine.map(|e|e.name()),
                "child_bytes":child_bytes, "frame_bytes":frame.len(), "statement_bytes":expected.len(),
                "checkpoint_us":us, "total_ms":total_ms, "recursive_verifier":false,
            })
        );
    } else {
        println!(
            "  {} B checkpoint verified in {us:.1} µs against the audited statement",
            frame.len()
        );
        println!(
            "  Full verification requires the captures and {child_bytes} B of child receipts."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn osaka_chain_selection() {
        let range = parse("26664656..26664659").unwrap();
        assert_eq!(range.steps, 4);
        assert_eq!(range, parse("26664656..=26664659").unwrap());
        assert_eq!(
            parse("26652316,26652317").unwrap(),
            parse("26652316..26652317").unwrap()
        );
        assert_eq!(
            parse("26651203x4").unwrap(),
            Plan {
                first: 26651203,
                steps: 4,
                mode: Mode::Repeat
            }
        );
        for s in [
            "",
            "26664656,26664658",
            "26664656,26664656",
            "26664656..26664655",
            "26651203x0",
            "26651203x-1",
            "26651203x4,26651203",
            "26664656..=",
            "18446744073709551616",
        ] {
            assert!(parse(s).is_err(), "{s}");
        }
    }
}
