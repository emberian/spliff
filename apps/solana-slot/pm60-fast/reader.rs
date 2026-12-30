unsafe extern "C" {
    fn check_aggregate(header: *const u8, body: *const u8, size: usize, prefix: usize) -> bool;
}

const MAX_PROOF: usize = 450_000;
fn verify(mut h: &[u8], body: &[u8]) -> Check<serde_json::Value> {
    check(
        h.len() == wire::HEADER && body.len() <= MAX_PROOF,
        "wire size",
    )?;
    // LEDGER
    check(
        flag == u8::from(slot == 482658242),
        "capture finality profile",
    )?;
    let current = markers(&mut first, slot, parent)?;
    check(
        first.is_empty() && block == current.block && bank == current.bank && poh == current.poh,
        "ledger markers",
    )?;
    let carried = target(current.cert, slot)?;
    check(
        carried.slot != parent || carried.id == current.parent_id,
        "carried target",
    )?;
    let mut same = None;
    if let Some(mut bytes) = second {
        let successor = markers(&mut bytes, slot + 1, slot)?;
        let signed = target(successor.cert, slot + 1)?;
        check(
            bytes.is_empty()
                && successor.parent_id == block
                && (signed.slot, signed.id) == (slot, block),
            "successor target",
        )?;
        same = Some(signed);
    }
    let start = Instant::now();
    let ok = unsafe {
        check_aggregate(
            header.as_ptr(),
            body.as_ptr(),
            body.len(),
            body.len() - s.len(),
        )
    };
    check(ok, "PM60 aggregate opening")?;
    Ok(serde_json::json!({
        "slot":slot,"verified":"signed_ledger_bls_and_pm60_aggregates",
        "same_slot_finality":same.is_some(),"finality":{"carried":carried.report(),"same_slot":same.as_ref().map(Certificate::report)},
        "execution_proven":false,"transaction_signatures_proven":false,"row_constraints_proven":false,
        "bls_proven":true,"opening_ms":start.elapsed().as_secs_f64()*1000.
    }))
}
fn run() -> Check<serde_json::Value> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    check(args.len() == 2, "usage: verify_slot_pm60 HEADER PROOF")?;
    let read = |i: usize, limit: usize| -> Check<Vec<u8>> {
        let mut b = vec![];
        File::open(&args[i])
            .map_err(|_| "open")?
            .take(limit as u64 + 1)
            .read_to_end(&mut b)
            .map_err(|_| "read")?;
        Ok(b)
    };
    verify(&read(0, wire::HEADER)?, &read(1, MAX_PROOF)?)
}
fn main() {
    let start = Instant::now();
    match run() {
        Ok(mut v) => {
            v["verify_ms"] = serde_json::json!(start.elapsed().as_secs_f64() * 1000.);
            println!("{v}");
        }
        Err(e) => {
            eprintln!("reject {e}");
            std::process::exit(1)
        }
    }
}
