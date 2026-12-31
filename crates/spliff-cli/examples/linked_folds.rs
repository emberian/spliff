//! Run one application proof per process to isolate peak RSS. Set BATCH_DIR
//! for native signature files. Set SPLIFF_FOLDED_TIMINGS=1 for device residency.
use serde_json::json;
use spliff_apps::{pq_sigs, rv64im, Result};
use spliff_core::{SpliffProof, TerminalProfile};
use spliff_ffi::{benchmark_args, fleet::Fleet};
use spliff_prover::{folded, try_prove_relation_with_profile};
use spliff_verify::{b4_folded, folded::FoldedLayout, links::fold::Layout, VerifierKey};
use std::{env, fs, path::Path, time::Instant};

fn peak_kib() -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|s| s.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn main() -> Result<()> {
    let (args, privacy) = benchmark_args(env::args().skip(1))?;
    let [name, n, device, route] = args.as_slice() else {
        return Err("expected JOB COUNT ENGINE (auto|pm60|wide) [--privacy MODE]".into());
    };
    let n = n.parse()?;
    let start = Instant::now();
    let w = match name.as_str() {
        "slh-dsa-64" | "leanxmss-blake3" | "leanxmss-sha256" => {
            let root = env::var_os("BATCH_DIR").ok_or("missing BATCH_DIR")?;
            pq_sigs::batch(name, Some(Path::new(&root)), Some(n))?
        }
        "ml-dsa-44" => pq_sigs::batch(name, None, Some(n))?,
        "state_rollup" => rv64im::rollup::execute(rv64im::rollup::Chain::example(n)?)?.witness,
        _ => rv64im::execute(name, n)?,
    };
    let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
    let fleet = Fleet::open(device)?;
    let engine = fleet.backend();
    let streams = w.streams();
    let s = &w.srel;
    let stmt = &w.statement;
    let profile = if name == "fibonacci" {
        TerminalProfile::CompactZk
    } else {
        TerminalProfile::ZeroAbortZk
    };
    let start = Instant::now();
    let proof = match route.as_str() {
        "auto" => try_prove_relation_with_profile(engine, s, stmt, &streams, privacy, profile),
        "pm60" => folded::prove_folded_standalone_with_engine(
            Some(engine),
            &VerifierKey::from_srel(s.clone()),
            stmt,
            &streams,
            privacy,
            profile,
        ),
        "wide" => spliff_prover::prove_folded_1024_with_engine(
            engine,
            &VerifierKey::from_srel(s.clone()),
            stmt,
            &streams,
            privacy,
            profile,
        ),
        _ => return Err("unknown proving route".into()),
    }
    .map_err(|e| format!("proving failed with {e:?}"))?;
    let prove_ms = start.elapsed().as_secs_f64() * 1e3;
    let peak = peak_kib();
    let vk = VerifierKey::from_srel(s.clone());
    let p = SpliffProof::from_bytes(&proof).ok_or("malformed SPLF60")?;
    assert!(!p.needs_replay());
    assert!(vk.verify_hiding(stmt, &proof, profile));
    for i in 0..25 {
        let mut changed = proof.clone();
        changed[(2 * i + 1) * proof.len() / 50] ^= 1 << (i % 8);
        assert!(!vk.verify(stmt, &changed));
    }
    let rows = streams
        .iter()
        .map(|t| t.total_rows() as usize)
        .collect::<Vec<_>>();
    let wide = route == "wide";
    let (layout, shapes) = match p.columns {
        5 => {
            let (l, shapes) = b4_folded::bundle_layout(s, rows.clone(), stmt, wide)
                .ok_or("invalid B4 schedule")?;
            (l, Some(shapes))
        }
        3 => (
            Layout::for_folded(s, rows.clone(), stmt, wide).ok_or("invalid PM60 schedule")?,
            None,
        ),
        _ => return Err("job used a direct receipt, increase the workload size".into()),
    };
    let fl = FoldedLayout::with_shapes(s, &layout, shapes.as_deref(), 0).ok_or("folded layout")?;
    println!(
        "{}",
        json!({
            "workload":name, "n":n, "engine":engine.name(), "route":route, "profile":format!("{profile:?}"),
            "privacy":format!("{privacy:?}"), "rows":rows, "k":fl.k, "columns":p.columns,
            "w0_rings":fl.w0_total, "prepare_ms":prepare_ms, "prove_ms":prove_ms,
            "peak_rss_kib":peak, "proof_bytes":proof.len(), "verified":true, "tamper_rejections":25,
        })
    );
    Ok(())
}
