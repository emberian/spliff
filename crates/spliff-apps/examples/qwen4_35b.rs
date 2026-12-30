//! Standalone reader for the public subclaims in the checkpoint benchmark.
//! The claimed endpoint digests come from the public statement. Callers
//! checking an existing claim should supply their own expected digests.
use spliff_apps::{
    zkml_and_contracts::qwen4_35b::{greedy_verifier, routers_verifier, Projections, Scope},
    Result,
};
use spliff_core::{SpliffProof, TerminalProfile};
use std::{fs, io::Write, path::Path, time::Instant};

fn components(model: &[u8], request: &[u8], dir: &Path) -> Result<()> {
    use spliff_apps::zkml_and_contracts::qwen4_35b::{verify_components, Components, Receipt};
    let mut files = Vec::new();
    let names = ["routers", "greedy", "moe"].map(String::from);
    for name in names
        .into_iter()
        .chain((48..63).map(|i| format!("moe-{i}")))
    {
        let path = dir.join(name);
        files.push((
            fs::read(path.join("statement.bin"))?,
            fs::read(path.join("proof.bin"))?,
        ));
    }
    let get = |i: usize| Receipt {
        statement: &files[i].0,
        proof: &files[i].1,
    };
    let set = Components {
        routers: get(0),
        greedy: get(1),
        layer0_moe: std::array::from_fn(|i| get(i + 2)),
    };
    verify_components(model, request, &set)?;
    println!("Verified 16 layer-zero integer MoE projection sets, 2560 router decisions and 16 argmaxes against the supplied digests.");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (args, range) = match args.as_slice() {
        [inputs @ .., flag, first, last] if flag == "--tamper" || flag == "--batch" => {
            let range = first.parse::<usize>()?..last.parse::<usize>()?;
            if range.is_empty() || range.end > 25 {
                return Err("bad tamper range".into());
            }
            (inputs, Some((range, flag == "--batch")))
        }
        all => (all, None),
    };
    let (inputs, emit) = match args {
        [inputs @ .., flag, file] if flag == "--emit-srel" => (inputs, Some(file)),
        _ => (args, None),
    };
    let [case, model, request, dir] = inputs else {
        return Err("usage: qwen4_35b CASE MODEL REQUEST DIRECTORY [--emit-srel NEW_FILE]".into());
    };
    let model = fs::read(model)?;
    let req = fs::read(request)?;
    if case == "components" && emit.is_none() && range.is_none() {
        return components(&model, &req, Path::new(dir));
    }
    let read = |file| fs::read(Path::new(dir).join(file));
    let mut proof = read("proof.bin")?;
    let mut stmt = read("statement.bin")?;
    let p = SpliffProof::from_bytes(&proof).ok_or("invalid SPLF60")?;
    if p.needs_replay()
        || !matches!(
            p.profile,
            TerminalProfile::CompactZk | TerminalProfile::ZeroAbortZk
        )
    {
        return Err("expected standalone CompactZk or ZeroAbortZk".into());
    }
    if case == "down-zero" && p.profile != TerminalProfile::ZeroAbortZk {
        return Err("expected a ZeroAbortZk receipt".into());
    }
    let digests = |n: usize| -> Result<&[[u8; 32]]> {
        Ok(stmt
            .get(..32 * n)
            .ok_or("missing public digests")?
            .as_chunks::<32>()
            .0)
    };
    let (vk, expected) = match case.as_str() {
        "routers" => routers_verifier(&model, &req, digests(2562)?)?,
        "greedy" => greedy_verifier(&model, &req, 0..16, digests(16)?)?,
        "greedy-first" => greedy_verifier(&model, &req, 0..1, digests(1)?)?,
        _ => {
            let (part, position) = match case.strip_prefix("moe-") {
                Some(index) => ("moe", index.parse::<usize>()?),
                None => (case.as_str(), 47),
            };
            let (scope, count, legacy_name) = match part {
                "down" | "down-zero" => (Scope::Down, 3, "qwen4-35b-a3b/routed-projections"),
                "expert" => (Scope::Expert(0), 5, "qwen4-35b-a3b/routed-projections"),
                "top8" => (Scope::Top8, 33, "qwen4-35b-a3b/routed-projections"),
                "moe" => (Scope::Moe, 43, "qwen4-35b-a3b/moe-projections"),
                _ => return Err("unknown case".into()),
            };
            let proj = Projections {
                layer: 0,
                position,
                scope,
            };
            let legacy = stmt
                .get(count * 32..)
                .and_then(|t| t.strip_prefix(b"SPLIFF-APP\x01"))
                .is_some_and(|rest| {
                    rest.len() >= 4 + legacy_name.len()
                        && rest[..4] == (legacy_name.len() as u32).to_le_bytes()
                        && &rest[4..4 + legacy_name.len()] == legacy_name.as_bytes()
                });
            if legacy {
                proj.verifier_unsalted(&model, &req, digests(count)?)?
            } else {
                proj.verifier(&model, &req, digests(count)?)?
            }
        }
    };
    if expected != stmt || (emit.is_none() && vk.srel.encode() != read("relation.srel")?) {
        return Err("unexpected public statement or relation".into());
    }
    if !vk.verify(&stmt, &proof) {
        return Err("receipt rejected".into());
    }
    if let Some(file) = emit {
        fs::File::create_new(file)?.write_all(&vk.srel.encode())?;
        println!("verified {case} and exported its relation");
        return Ok(());
    }
    assert_eq!(std::env::var("RAYON_NUM_THREADS")?, "1");
    if let Some((range, batch)) = range {
        if batch {
            let start = Instant::now();
            assert!(vk.verify(&stmt, &proof));
            println!("{:.3}", start.elapsed().as_secs_f64() * 1e3);
        }
        for i in range {
            let at = i * (proof.len() - 1) / 24;
            proof[at] ^= 1 << (i % 8);
            assert!(!vk.verify(&stmt, &proof));
            proof[at] ^= 1 << (i % 8);
            println!("{i}");
        }
        return Ok(());
    }
    let mut ns = [0u64; 5];
    for n in &mut ns {
        let start = Instant::now();
        assert!(vk.verify(&stmt, &proof));
        *n = start.elapsed().as_nanos() as u64;
    }
    ns.sort_unstable();
    stmt[0] ^= 1;
    assert!(!vk.verify(&stmt, &proof));
    println!(
        "{case},{:?},{},{},{:.3}",
        p.profile,
        p.columns,
        proof.len(),
        ns[2] as f64 / 1e6
    );
    Ok(())
}
