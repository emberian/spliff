//! Linux driver for release receipts. Copy to spliff-cli/examples in an export.
use serde_json::json;
use spliff_apps::{hashes, pq_sigs, recursion, rv64im, zkml_and_contracts as apps, Result};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile::*};
use spliff_ffi::fleet::Fleet;
use spliff_prover::try_prove_relation_with_profile;
use spliff_verify::{links::fold::Layout, VerifierKey};
use std::{env, fs, path::Path, process::Command, time::Instant};

fn uptime() -> Result<f64> {
    let stamp = Command::new("uptime").output()?;
    assert!(stamp.status.success());
    eprint!("{}", String::from_utf8_lossy(&stamp.stdout));
    Ok(fs::read_to_string("/proc/loadavg")?
        .split_whitespace()
        .next()
        .unwrap()
        .parse()?)
}

fn verify(dir: &Path) -> Result<()> {
    assert_eq!(rayon::current_num_threads(), 1);
    let mut proof = fs::read(dir.join("proof.bin"))?;
    let mut stmt = fs::read(dir.join("statement.bin"))?;
    let parsed = SpliffProof::from_bytes(&proof)
        .or_else(|| SpliffProof::from_bytes_co_spliff(&proof))
        .ok_or("bad receipt")?;
    assert!(!parsed.needs_replay());
    let profile = parsed.profile;
    let key = fs::read(dir.join("relation.srel"))?;
    let load = uptime()?;
    let start = Instant::now();
    let vk = if key.starts_with(b"SRPG") {
        recursion::key::decode_receipt_keys(&key)
            .unwrap()
            .pop()
            .unwrap()
    } else {
        VerifierKey::from_srel(SrelBundle::decode(&key).unwrap())
    };
    let check = |s: &[u8], p: &[u8]| vk.verify_hiding(s, p, profile);
    assert!(check(&stmt, &proof));
    let first_ms = start.elapsed().as_secs_f64() * 1000.;
    let rows = parsed
        .tables
        .iter()
        .map(|t| t.active_rows as usize)
        .collect::<Vec<_>>();
    let k = match parsed.columns {
        1 => 1,
        3 => {
            Layout::for_folded(&vk.srel, rows.clone(), &stmt, false)
                .unwrap()
                .k
        }
        5 => {
            spliff_verify::b4_folded::layout(&vk.srel, rows[0], &stmt)
                .unwrap()
                .0
                .k
        }
        _ => panic!("unexpected columns"),
    };
    if parsed.columns != 1 {
        for (t, n) in parsed.tables.iter().zip(&rows) {
            assert_eq!(t.num_panels as usize, n.div_ceil(k));
        }
    }
    for i in 0..25 {
        let p = (proof.len() - 1) * i / 24;
        proof[p] ^= 1 << (i % 8);
        assert!(!check(&stmt, &proof));
        proof[p] ^= 1 << (i % 8);
    }
    stmt[0] ^= 1;
    assert!(!check(&stmt, &proof));
    stmt[0] ^= 1;
    assert!(check(&stmt, &proof));
    let mut times = [0.; 3];
    for v in &mut times {
        let start = Instant::now();
        assert!(check(&stmt, &proof));
        *v = start.elapsed().as_secs_f64() * 1000.;
    }
    times.sort_by(f64::total_cmp);
    let wires = vk
        .srel
        .tables
        .iter()
        .map(|t| t.num_wires)
        .collect::<Vec<_>>();
    println!(
        "{}",
        json!({"load1":load,"first_ms":first_ms,"ms":times[1],"times":times,"rejected":25,
        "profile":format!("{profile:?}"),"tag":profile as u8,"rank":profile.rank(),"secret_rings":profile.secret_rings(),
        "columns":parsed.columns,"k":k,"rows":rows,"wires":wires,"bytes":proof.len(),"expanded":vk.srel.encode().len()})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let dir = Path::new(&args[1]);
    let name = args[0].as_str();
    if name == "verify" {
        return verify(dir);
    }
    let n: usize = args[2].parse()?;
    let engine = Fleet::open(&args[3])?;
    let profile = match name {
        "spl" | "shielded" | "delegation" | "recursion" => CompactZk,
        _ => ZeroAbortZk,
    };
    let mut count = n;
    let w = match name {
        "spl" => apps::contract("spl", 1)?,
        "shielded" => apps::contract("shielded-transfer", 1)?,
        "delegation" => apps::threshold_delegation(n, apps::Threshold::new(16, 24)?)?,
        "state_rollup" => {
            let r = rv64im::rollup::execute(rv64im::rollup::Chain::example(n)?)?;
            count = r.retirements;
            r.witness
        }
        "rv_sha256" | "rv_chacha20" | "rv_ipv4" => rv64im::execute(&name[3..], n)?,
        "ml-dsa-44" => pq_sigs::batch(name, None, Some(n))?,
        "leanxmss-blake3" | "slh-dsa-64" => {
            pq_sigs::batch(name, Some(Path::new("batch")), Some(n))?
        }
        "recursion" => {
            let children = recursion::batch(engine.backend(), n, profile)?;
            let w = recursion::aggregate_proofs(&children, profile, recursion::SlotProduct::Ntt16)?;
            assert_eq!(
                w.statement,
                [
                    recursion::child_relation().vk_digest(),
                    recursion::statements_digest(&children)
                ]
                .concat()
            );
            fs::write(
                dir.join("child-key"),
                recursion::child_relation().vk_digest(),
            )?;
            fs::write(
                dir.join("tags"),
                children.iter().map(|c| c.statement[0]).collect::<Vec<_>>(),
            )?;
            w
        }
        _ => hashes::batch(hashes::Hash::parse(name)?, n, false)?,
    };
    if args.get(4).map(String::as_str) == Some("stage") {
        use spliff_prover::{replay_seed, FusedTableEngine};
        let vk = VerifierKey::from_srel(w.srel.clone());
        let seed = replay_seed(&vk.vk_digest, blake3::hash(&w.statement).as_bytes(), 0);
        let [input] = w.streams()[..] else {
            return Err("expected a single table".into());
        };
        let run = |e: &dyn FusedTableEngine| {
            e.prove_table_fused(0, &w.srel.tables[0], input, &seed, PrivacyMode::default())
        };
        let reference = run(&spliff_cpu::CpuEngine::new());
        for trial in 0..=3 {
            let load = uptime()?;
            let now = Instant::now();
            let state = run(engine.backend());
            let ms = now.elapsed().as_secs_f64() * 1000.;
            assert_eq!(
                state.panel_commitments_digest,
                reference.panel_commitments_digest
            );
            assert_eq!(state.folded_b4_cm, reference.folded_b4_cm);
            assert_eq!(state.folded_z, reference.folded_z);
            state.telemetry.assert_no_reread_regression();
            println!(
                "{}",
                json!({"name":name,"n":n,"trial":trial,"load1":load,"stage1_ms":ms,
                "wires":w.srel.tables[0].num_wires,"panels":state.num_panels,
                "digest":blake3::Hash::from(state.panel_commitments_digest).to_hex().to_string()})
            );
        }
        return Ok(());
    }
    let key = if name == "recursion" {
        recursion::key::Program::Direct(recursion::SlotProduct::Ntt16).encode(
            n,
            profile,
            w.srel.vk_digest(),
        )?
    } else {
        w.srel.encode()
    };
    fs::write(dir.join("relation.srel"), key)?;
    fs::write(dir.join("statement.bin"), &w.statement)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let streams = w.streams();
    for trial in 0..=3 {
        let load = uptime()?;
        let start = Instant::now();
        let proof = try_prove_relation_with_profile(
            engine.backend(),
            &w.srel,
            &w.statement,
            &streams,
            PrivacyMode::default(),
            profile,
        )
        .map_err(|e| format!("prover: {e:?}"))?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let status = fs::read_to_string("/proc/self/status")?;
        let rss = status
            .lines()
            .find(|s| s.starts_with("VmHWM:"))
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<f64>()?
            / 1024.;
        let parsed = SpliffProof::from_bytes(&proof).unwrap();
        assert!(vk.verify_hiding(&w.statement, &proof, profile));
        if name == "state_rollup" {
            assert_eq!(
                rv64im::rollup::verifier(n, &w.statement, &proof)?.vk_digest,
                vk.vk_digest
            );
        }
        fs::write(dir.join(format!("{trial}.bin")), &proof)?;
        println!(
            "{}",
            json!({"name":name,"n":count,"engine":args[3],"trial":trial,"load1":load,
            "privacy":format!("{:?}",PrivacyMode::default()),"proof_bytes":proof.len(),
            "columns":parsed.columns,"prove_ms":ms,"peak_rss_mib":rss})
        );
    }
    Ok(())
}
