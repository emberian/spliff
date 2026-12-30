//! Payment reachability demo. Save ordinary SPLF60 files or one framed tip.
use super::*;
use spliff_apps::payment_accumulator::{verify_payment_tip, PaymentReceipt, State, StepCircuit};

pub(super) fn run(name: &str, mut args: impl Iterator<Item = String>) -> Result<()> {
    let tree = name == "tree";
    let mut n = 8usize;
    let mut profile = TerminalProfile::CompactZk;
    let mut device = "cpu".to_owned();
    let (mut tip, mut out, mut statement, mut srel) = (None, None, None, None);
    let mut bench = false;
    let mut replay = None;
    while let Some(k) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value after {k}"))
        };
        match k.as_str() {
            "--steps" if !tree => n = value()?.parse()?,
            "--leaves" if tree => n = value()?.parse()?,
            "--engine" => device = value()?,
            "--profile" => profile = parse_profile(&value()?)?,
            "--out" => out = Some(PathBuf::from(value()?)),
            "--tip" => tip = Some(PathBuf::from(value()?)),
            "--replay" => replay = Some(PathBuf::from(value()?)),
            "--srel" => srel = Some(PathBuf::from(value()?)),
            "--statement" => statement = Some(PathBuf::from(value()?)),
            "--benchmark" => bench = true,
            _ => return Err(format!("unexpected {name} option {k}").into()),
        }
    }
    if n == 0 {
        return Err("expected a positive payment count".into());
    }
    let genesis = State {
        debit: 10u64
            .checked_mul(n as u64)
            .ok_or("payment count too large")?,
        credit: 0,
    };
    let circuit = StepCircuit::new(profile)?;
    let amount = |i: usize| [1, 4, 10][i % 3];
    let paid = 15 * (n as u64 / 3) + [0, 1, 5][n % 3];
    let expected = State {
        debit: genesis.debit - paid,
        credit: paid,
    };
    if let Some(path) = replay {
        if bench || device != "cpu" || [out, tip, srel, statement].iter().any(Option::is_some) {
            return Err("use --replay with just the count and profile".into());
        }
        let receipt =
            PaymentReceipt::from_bytes(&std::fs::read(path)?).ok_or("invalid payment frame")?;
        if !verify_payment_tip(&circuit, &genesis, &expected, n as u64, &receipt) {
            return Err("payment tip rejected".into());
        }
        println!("Verified reachability for {n} payments");
        return Ok(());
    }
    let fleet = Fleet::open(&device)?;
    let engine = fleet.backend();
    let mut steps_ms = Vec::new();
    let start = Instant::now();
    let acc = if tree {
        let payments: Vec<_> = (0..n).map(amount).collect();
        circuit.scan_tree(engine, genesis, &payments)?
    } else {
        let mut prev = circuit.leaf(engine, genesis, amount(0))?;
        if bench {
            steps_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }
        for i in 1..n {
            let t = Instant::now();
            prev = circuit.advance(engine, &prev, amount(i))?;
            if bench {
                steps_ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        prev
    };
    let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
    let history = circuit.check_history(&acc)?;
    let receipt = acc.tip();
    let frame = receipt.to_bytes();
    let opened = circuit
        .opening(genesis, expected, n as u64, receipt)
        .ok_or("tip rejected")?;
    let trials = if bench { 51 } else { 1 };
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let start = Instant::now();
        let decoded = PaymentReceipt::from_bytes(&frame).ok_or("invalid payment frame")?;
        if !verify_payment_tip(&circuit, &genesis, &expected, n as u64, &decoded) {
            return Err("payment tip rejected".into());
        }
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let us = times[trials / 2];
    let nodes = if tree { 2 * n - 1 } else { n };
    if let Some(path) = srel {
        save(path, &circuit.relation().encode())?;
    }
    if let Some(path) = statement {
        save(path, receipt.statement())?;
    }
    if let Some(path) = out {
        save(path, receipt.proof())?;
    }
    if let Some(path) = tip {
        save(path, &frame)?;
    }
    if bench {
        println!(
            "{}",
            serde_json::json!({
                "relation": "payment_accumulator", "child_verification": "native",
                "workload": name, "payments": n, "nodes": nodes,
                "trace": engine.name(), "profile": profile_name(profile),
                "prove_total_ms": elapsed_ms, "steps_ms": steps_ms,
                "native_median_us": us, "trials": trials, "proof_bytes": receipt.proof().len(),
                "statement_bytes": receipt.statement().len(), "tip_bytes": frame.len(),
                "norm_sq": opened.norm_sq.to_string(), "bound_sq": opened.bound_sq.to_string(),
                "max_abs": opened.max_abs,
                "reset_norm_sq": history.map(|x| x.norm_sq.to_string()),
                "reset_bound_sq": history.map(|x| x.bound_sq.to_string()),
                "reset_max_abs": history.map(|x| x.max_abs),
            })
        );
    } else {
        println!("Payment accumulator · {name} · {n} payments · {nodes} two-column proofs");
        println!(
            "  ({}, {}) → ({}, {}) · {}",
            genesis.debit,
            genesis.credit,
            expected.debit,
            expected.credit,
            profile_name(profile)
        );
        println!(
            "  {} trace · CPU openings and child verification · {elapsed_ms:.3} ms total",
            engine.name()
        );
        println!("  {} proof bytes + {} statement bytes · {} KiB fixed frame · tip verified in {us:.1} µs",
            receipt.proof().len(), receipt.statement().len(), frame.len()/1024);
        println!(
            "  Squared response norm {} of {}",
            opened.norm_sq, opened.bound_sq
        );
        if let Some(x) = history {
            println!(
                "  Private accumulator squared norm {} of {}",
                x.norm_sq, x.bound_sq
            );
        }
    }
    Ok(())
}
