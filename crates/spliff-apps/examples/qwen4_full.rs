use spliff_apps::{qwen4_full::*, Result};
use std::{env, fs::File, io::Write, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let dir = Path::new(args.get(1).ok_or("provide the model directory")?);
    if args.get(2).is_some_and(|s| s == "setup") {
        let output = args.get(3).ok_or("provide new catalog path")?;
        let cat = FullQwen4Catalog::build(dir)?;
        let bytes = cat.to_bytes();
        let copy = FullQwen4Catalog::from_bytes(&bytes, MODEL_ROOT)?;
        println!(
            "{} tensors, {} bytes, root {}",
            copy.tensors().len(),
            bytes.len(),
            blake3::Hash::from(copy.root())
        );
        File::create_new(output)?.write_all(&bytes)?;
        return Ok(());
    }
    let model = FullQwen4IntModel::open(dir)?;
    println!("root {}", blake3::Hash::from(model.root()));
    let steps = args
        .get(3)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(3);
    if !(1..=CONTEXT).contains(&steps) {
        return Err("bad step count".into());
    }
    match args.get(2).map(String::as_str) {
        Some("coverage") => {
            model.record_pages();
            let trace = model.forward(&[9419, 1814])?;
            let count = || {
                model
                    .accessed_pages()
                    .into_iter()
                    .map(|(s, _)| s)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
            };
            let next = trace.tokens.last().unwrap().head.next_token_id;
            println!("main {} tensors, next {next}", count());
            let draft = model.draft(&trace, next)?;
            println!(
                "with NextN {} tensors, proposal {}",
                count(),
                draft.head.next_token_id
            );
            if count() != model.catalog().tensors().len() {
                return Err("incomplete tensor coverage".into());
            }
        }
        Some("compare") | None => {
            compare(&model, &[9419, 1814], steps)?;
            compare(&model, &[760, 6511, 314, 9338, 369], steps)?;
        }
        Some(ids) => compare(
            &model,
            &ids.split(',')
                .map(str::parse)
                .collect::<std::result::Result<Vec<u32>, _>>()?,
            steps,
        )?,
    }
    Ok(())
}

fn top5(logits: &[f64]) -> Vec<(usize, f64)> {
    let mut v: Vec<_> = logits.iter().copied().enumerate().collect();
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(5);
    v
}

fn compare(m: &FullQwen4IntModel, prompt: &[u32], steps: usize) -> Result<()> {
    let mut int = DecodeState::default();
    let mut float = FloatState::default();
    let mut a = Vec::new();
    let mut b = Vec::new();
    println!("prompt {prompt:?}");
    for i in 0..prompt.len() + steps - 1 {
        let token = |generated: &[u32]| {
            if i < prompt.len() {
                prompt[i]
            } else {
                *generated.last().unwrap()
            }
        };
        let t = m.decode(&mut int, token(&a), &mut CpuBackend)?;
        let f = m.decode_float(&mut float, token(&b))?;
        if i + 1 < prompt.len() {
            continue;
        }
        let logits: Vec<_> = t
            .head
            .logits
            .iter()
            .map(|&v| f64::from(v) / f64::from(SCALE))
            .collect();
        let x = top5(&logits);
        let y = top5(&f.head.logits);
        let overlap = x
            .iter()
            .filter(|(j, _)| y.iter().any(|(k, _)| j == k))
            .count();
        let rms = (logits
            .iter()
            .zip(&f.head.logits)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / VOCAB as f64)
            .sqrt();
        println!("position {i} same_prefix={} top5_overlap={overlap} rmse={rms:.6}\n  Q20 {x:.6?}\n  f64 {y:.6?}",a==b);
        a.push(t.head.next_token_id);
        b.push(f.head.next_token_id);
    }
    println!("generated Q20 {a:?}, f64 {b:?}");
    Ok(())
}
