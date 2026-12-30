//! Standalone reader. The public model is provided by the verifier.
//! No private index, opening seed, checkpoint or transcript pin is read.
use native_int4_pm60::{
    model::Model,
    terminal::{Verifier, PROBES},
    Result,
};
use std::{env, fs, hint::black_box, time::Instant};
fn main() -> Result<()> {
    let a: Vec<_> = env::args().skip(1).collect();
    if !(4..=5).contains(&a.len()) {
        return Err("usage: q4-verify MODEL REQUEST SCHEDULE|- RECEIPT [TRIALS]".into());
    }
    let model = fs::read(&a[0])?;
    let mut req = fs::read(&a[1])?;
    let s = if a[2] == "-" {
        None
    } else {
        Some(fs::read(&a[2])?)
    };
    let schedule = s.as_deref();
    let mut proof = fs::read(&a[3])?;
    let start = Instant::now();
    let v = Verifier::new(Model::parse(&model)?);
    let setup_ms = start.elapsed().as_secs_f64() * 1e3;
    if !v.check(&req, schedule, &proof) {
        return Err("invalid fold receipt".into());
    }
    if a.len() == 4 {
        println!("valid PM60 folded-vector opening");
        return Ok(());
    }
    let count = a[4].parse::<usize>()?;
    if !(1..=100000).contains(&count) {
        return Err("invalid trials".into());
    }
    for i in PROBES {
        proof[i] ^= 1;
        if v.check(&req, schedule, &proof) {
            return Err("accepted changed receipt".into());
        }
        proof[i] ^= 1;
    }
    if v.check(&req, schedule, &proof[..proof.len() - 1]) {
        return Err("accepted truncation".into());
    }
    req[12] ^= 1;
    if v.check(&req, schedule, &proof) {
        return Err("accepted different request".into());
    }
    req[12] ^= 1;
    let mut samples = Vec::with_capacity(count);
    for i in 0..count + 20 {
        let t = Instant::now();
        if !black_box(v.check(&req, schedule, &proof)) {
            return Err("unstable verification".into());
        }
        if i >= 20 {
            samples.push(t.elapsed().as_secs_f64() * 1e3)
        }
    }
    samples.sort_by(f64::total_cmp);
    println!(
        r#"{{"trials":{count},"prepare_ms":{setup_ms:.6},"median_ms":{:.6},"p95_ms":{:.6},"receipt_bytes":{},"schedule_bytes":{},"rejected":25}}"#,
        samples[count / 2],
        samples[(95 * count).div_ceil(100) - 1],
        proof.len(),
        schedule.map_or(0, |x| x.len())
    );
    Ok(())
}
