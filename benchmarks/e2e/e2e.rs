//! Run one workload per process. Pass multiple engines for interleaved rounds.
use serde_json::json;
use spliff_apps::{hashes, pq_sigs, rv64im, zkml_and_contracts as apps, Result};
use spliff_core::{
    srel::SparseRow, BitSliceOp, SpliffProof, SrelBundle, TableSpec, TerminalProfile,
};
use spliff_ffi::fleet::Fleet;
use spliff_prover::{
    folded::{FALLBACK, STAGE_NS},
    try_prove_relation_with_profile, TableInputStream,
};
use spliff_verify::VerifierKey;
use std::{collections::BTreeMap, fs, path::Path, sync::atomic::Ordering::Relaxed, time::Instant};
use TerminalProfile::*;

// Same inputs as terminal_profiles.rs and standalone.rs in spliff-prover/tests.
struct Rows(u64, bool);
impl TableInputStream for Rows {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        let pitch = n.div_ceil(32);
        for i in 0..n {
            let row = start as usize + i;
            if self.1 {
                p[i] = (row & 1) as u32;
            }
            for j in 0..2 {
                h[j * pitch + i / 32] |= (((row >> (j + self.1 as usize)) & 1) as u32) << (i % 32);
            }
        }
    }
}

fn small(adder: bool) -> (SrelBundle, Vec<u8>, Rows) {
    use BitSliceOp::*;
    let t = if adder {
        TableSpec {
            name: "adder".into(),
            num_wires: 7,
            public_ties: 1,
            num_hints: 2,
            onehot_chunks: vec![],
            forward_schedule: vec![
                Hint {
                    dst: 3,
                    hint_idx: 0,
                },
                Hint {
                    dst: 4,
                    hint_idx: 1,
                },
                SkipAdd {
                    dst_lo: 5,
                    dst_hi: 6,
                    inputs: [2, 2, 3, 3, 4, 4, 0],
                },
            ],
            constraints: vec![
                SparseRow::affine_bit(vec![(2, 1), (3, 1), (4, 1), (6, -2)]),
                SparseRow::weighted([(2, 1, 31), (3, 1, 31), (4, 1, 31), (5, -1, 31), (6, -1, 32)]),
            ],
        }
    } else {
        TableSpec {
            name: "and".into(),
            num_wires: 5,
            public_ties: 0,
            num_hints: 2,
            onehot_chunks: vec![],
            constraints: vec![SparseRow {
                terms: vec![(4, 1)],
                mul_pair: Some((2, 3)),
            }],
            forward_schedule: vec![
                Hint {
                    dst: 2,
                    hint_idx: 0,
                },
                Hint {
                    dst: 3,
                    hint_idx: 1,
                },
                And { dst: 4, a: 2, b: 3 },
            ],
        }
    };
    let (name, n, stmt, rows) = if adder {
        let (name, tables, rows) = ("adder-19", 19usize, 40u64);
        let mut stmt = vec![0xaa; tables * rows as usize / 8];
        stmt.extend_from_slice(b"SPLIFF-APP\x01");
        stmt.extend_from_slice(&(name.len() as u32).to_le_bytes());
        stmt.extend_from_slice(name.as_bytes());
        stmt.extend_from_slice(&0u64.to_le_bytes());
        for _ in 0..tables {
            stmt.extend_from_slice(&rows.to_le_bytes());
        }
        (name, tables, stmt, rows)
    } else {
        ("terminal", 1, b"44 rows".to_vec(), 44)
    };
    (
        SrelBundle {
            name: name.into(),
            tables: vec![t; n],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        },
        stmt,
        Rows(rows, adder),
    )
}

#[cfg(target_os = "linux")]
fn peak_mib() -> f64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|x| x.starts_with("VmHWM:")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<f64>()
        .unwrap()
        / 1024.
}
#[cfg(windows)]
fn peak_mib() -> f64 {
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(h: isize, p: *mut u8, len: u32) -> i32;
    }
    // PROCESS_MEMORY_COUNTERS starts with cb, PageFaultCount and PeakWorkingSetSize.
    let mut words = [0usize; 10];
    let size = std::mem::size_of_val(&words) as u32;
    assert_ne!(
        unsafe { GetProcessMemoryInfo(-1, words.as_mut_ptr().cast(), size) },
        0
    );
    words[1] as f64 / 1048576.
}

fn main() -> Result<()> {
    let (args, privacy) = spliff_ffi::benchmark_args(std::env::args().skip(1))?;
    if args.len() < 4 {
        return Err("expected CASE N ROUNDS ENGINE... [--privacy MODE]".into());
    }
    let name = args[0].as_str();
    let n = args[1].parse::<usize>()?;
    let rounds = args[2].parse::<usize>()?;
    let engines = args[3..]
        .iter()
        .map(|s| Fleet::open(s))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let profile = match name {
        "compact" | "shielded" | "delegation" | "fibonacci" => CompactZk,
        "stat72" => StatisticalLhlZk72,
        _ => ZeroAbortZk,
    };
    let w;
    let small_case;
    let (s, stmt, streams) = match name {
        "compact" | "zero" | "stat72" | "adder19" => {
            small_case = small(name == "adder19");
            let (s, stmt, rows) = &small_case;
            assert_eq!(n, rows.0 as usize);
            (s, stmt, vec![rows as &dyn TableInputStream; s.tables.len()])
        }
        _ => {
            w = match name {
                "shielded" => apps::contract("shielded-transfer", n)?,
                "delegation" => apps::threshold_delegation(n, apps::Threshold::new(16, 24)?)?,
                "fibonacci" | "rv_sha256" | "mul_chain50" => {
                    rv64im::execute(name.trim_start_matches("rv_"), n)?
                }
                "ml-dsa-44" => pq_sigs::batch(name, None, Some(n))?,
                "leanxmss-blake3" | "slh-dsa-64" => {
                    pq_sigs::batch(name, Some(Path::new("batch")), Some(n))?
                }
                _ => hashes::batch(hashes::Hash::parse(name)?, n, false)?,
            };
            (&w.srel, &w.statement, w.streams())
        }
    };
    if name == "sha256" {
        assert_eq!(s.tables[0].num_wires, hashes::SHA_BITS)
    }
    let bytes = s.encode();
    let vk = VerifierKey::from_srel_with_digest(
        SrelBundle::decode(&bytes).ok_or("invalid SREL")?,
        blake3::hash(&bytes).into(),
    );
    let rows: Vec<_> = streams.iter().map(|x| x.total_rows()).collect();
    let wires: Vec<_> = s.tables.iter().map(|x| x.num_wires).collect();
    eprintln!("case={name} n={n} rows={rows:?} widths={wires:?}");
    for trial in usize::from(rounds == 1)..=rounds {
        for order in 0..engines.len() {
            let i = (trial + order) % engines.len();
            let engine = &args[i + 3];
            let load = fs::read_to_string("/proc/loadavg")
                .ok()
                .and_then(|x| x.split_whitespace().next()?.parse::<f64>().ok());
            let start = Instant::now();
            let proof = try_prove_relation_with_profile(
                engines[i].backend(),
                s,
                stmt,
                &streams,
                privacy,
                profile,
            )
            .map_err(|e| format!("{name} {engine} {e:?}"))?;
            let total = start.elapsed().as_secs_f64() * 1e3;
            let peak = peak_mib();
            let parsed = SpliffProof::from_bytes(&proof).ok_or("malformed SPLF60")?;
            assert!(!parsed.needs_replay());
            assert_eq!(parsed.profile, profile);
            let stage = STAGE_NS.swap(0, Relaxed);
            let resident = spliff_prover::folded::RESIDENT.swap(false, Relaxed);
            let fallback = FALLBACK.swap(false, Relaxed);
            let mut panels = BTreeMap::new();
            for (device, count) in spliff_cpu::composite::TRACE.lock().unwrap().drain(..) {
                *panels.entry(device).or_insert(0usize) += count;
            }
            if fallback {
                panels.clear();
            }
            if stage > 0 && !fallback && !resident {
                let count: usize = s
                    .tables
                    .iter()
                    .zip(&rows)
                    .map(|(t, &n)| {
                        let (pack, k) = spliff_core::b4::layout(t.num_wires as usize).unwrap();
                        (n as usize).div_ceil(pack * k)
                    })
                    .sum();
                if panels.is_empty() {
                    panels.insert(engines[i].backend().name(), count);
                }
                assert_eq!(panels.values().sum::<usize>(), count);
            }
            assert!(vk.verify_hiding(stmt, &proof, profile), "standalone verification failed");
            let mut other = stmt.clone();
            other[0] ^= 1;
            assert!(!vk.verify(&other, &proof));
            let mut times = [0.; 5];
            for t in &mut times {
                let begin = Instant::now();
                let ok = vk.verify(stmt, &proof);
                *t = begin.elapsed().as_secs_f64() * 1e6;
                assert!(ok);
            }
            times.sort_by(f64::total_cmp);
            if let Ok(dir) = std::env::var("FIXTURES") {
                let dir = Path::new(&dir).join(name);
                fs::create_dir(&dir)?;
                fs::write(dir.join("relation.srel"), &bytes)?;
                fs::write(dir.join("statement.bin"), stmt)?;
                fs::write(dir.join("proof.bin"), &proof)?;
            }
            println!(
                "{}",
                json!({"workload":name,"n":n,"engine":engine,"trial":trial,"order":order+1,
                "profile":format!("{profile:?}"),"rows":rows,"wires":wires,"columns":parsed.columns,
                "privacy":format!("{privacy:?}"),"masks_transcript":vk.masks_transcript(&proof),
                "needs_replay":parsed.needs_replay(),"stage1_ms":(stage>0).then_some(stage as f64/1e6),
                "total_prove_ms":total,"proof_bytes":proof.len(),"peak_rss_mib":peak,
                "standalone_verify_us":times[2],"panels":panels,"resident":resident,"fallback":fallback,"load1":load})
            );
        }
    }
    Ok(())
}
