//! Run one fresh proving job, or verify an existing fixture in a separate process.
//! Use --release --features folded-profile and SPLIFF_FOLDED_TIMINGS=1.
//! For tree signatures set BATCH_DIR to the directory of native signature batches.
//! The rv64im job runs the SHA-256 guest. Other guests use their own names.
//! Set RAYON_NUM_THREADS for proving. Use one for the verify command.
//! SPLIFF_FRESH_POINTS=1 clears public matrix projections between samples.
use spliff_apps::{hashes, pq_sigs, rv64im, Result};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile};
use spliff_prover::{folded, prove_b4_standalone_with_engine, FusedTableEngine};
use spliff_verify::pcs::{
    layers::{logup, Layer, Shape, LEAF_LOW_RINGS},
    PCS_RANK,
};
use spliff_verify::{b4_folded, folded::FoldedLayout, links::fold::Layout, profile, VerifierKey};
use std::{env, fs, path::Path, time::Instant};

fn times() -> String {
    profile::take()
        .into_iter()
        .map(|(name, t)| format!(" {name}={:.3}", t.as_secs_f64() * 1e3))
        .collect()
}

fn folded_layout(
    srel: &SrelBundle,
    rows: Vec<usize>,
    statement: &[u8],
    wide: bool,
    b4: bool,
) -> Result<FoldedLayout> {
    let (layout, shapes) = if b4 {
        let (layout, shapes) =
            b4_folded::bundle_layout(srel, rows, statement, wide).ok_or("ineligible B4 layout")?;
        (layout, Some(shapes))
    } else {
        let layout =
            Layout::for_folded(srel, rows, statement, wide).ok_or("ineligible PM60 layout")?;
        (layout, None)
    };
    FoldedLayout::with_shapes(srel, &layout, shapes.as_deref(), 0)
        .ok_or_else(|| "folded layout".into())
}

fn response_width(leaf: usize, profile: TerminalProfile) -> usize {
    leaf + LEAF_LOW_RINGS + spliff_verify::sumcheck::bank_width(profile, 0, false)
}

fn verify(dir: &Path) -> Result<()> {
    assert_eq!(rayon::current_num_threads(), 1);
    let mut proof = fs::read(dir.join("proof.bin"))?;
    let mut stmt = fs::read(dir.join("statement.bin"))?;
    let bytes = fs::read(dir.join("relation.srel"))?;
    let init = Instant::now();
    let mut timer = profile::Span::new("decode_srel");
    let srel = SrelBundle::decode(&bytes).ok_or("srel")?;
    timer.next("digest_srel");
    let digest = *blake3::hash(&bytes).as_bytes();
    timer.next("prepare_key");
    let vk = VerifierKey::from_srel_with_digest(srel, digest);
    drop(timer);
    println!(
        "init_vk_ms={:.3}{}",
        init.elapsed().as_secs_f64() * 1e3,
        times()
    );
    let tag = SpliffProof::profile_from_bytes(&proof).ok_or("profile")?;
    let fresh = env::var("SPLIFF_FRESH_POINTS").as_deref() == Ok("1");
    let mut samples = Vec::new();
    for i in 0..11 {
        if fresh && i != 0 {
            vk.clear_folded_projections();
        }
        let start = Instant::now();
        assert!(vk.verify(&stmt, &proof));
        let elapsed = start.elapsed();
        let stages = times();
        if i == 0 {
            println!("cold_ms={:.3}{stages}", elapsed.as_secs_f64() * 1e3);
        } else if i >= 2 {
            samples.push((elapsed, stages));
        }
    }
    samples.sort_by_key(|s| s.0);
    let (median, stages) = &samples[samples.len() / 2];
    println!(
        "verify_ms={:.3} fresh_points={fresh}{stages}",
        median.as_secs_f64() * 1e3
    );
    for i in 0..25 {
        let j = (proof.len() - 1) * i / 24;
        proof[j] ^= 1 << (i % 8);
        assert!(!vk.verify(&stmt, &proof));
        proof[j] ^= 1 << (i % 8);
    }
    if !stmt.is_empty() {
        stmt[0] ^= 1;
        assert!(!vk.verify(&stmt, &proof));
        stmt[0] ^= 1;
    }
    assert!(vk.verify_hiding(&stmt, &proof, tag));
    let opening = vk
        .verify_folded_opening(&stmt, &proof, tag)
        .ok_or("opening")?;
    let p = SpliffProof::from_bytes(&proof).ok_or("proof")?;
    // Recover the panel width just as folded::verify_inner does. Both
    // PM60 widths use the same column tag.
    let wide = vk.srel.has_link_protocol()
        && p.tables.iter().any(|t| {
            t.active_rows > 512 && u64::from(t.num_panels) == t.active_rows.div_ceil(1024)
        });
    let rows = p.tables.iter().map(|t| t.active_rows as usize).collect();
    let fl = folded_layout(&vk.srel, rows, &stmt, wide, p.columns == 5)?;
    let n = (response_width(fl.terminal_rings(), tag) + tag.rank()) * 64;
    assert_eq!(opening.response.len(), n);
    assert_eq!(
        opening.bound_sq,
        (2 * n as u128) << (2 * tag.rice(p.columns))
    );
    assert!(opening.norm_sq <= opening.bound_sq);
    println!(
        "response_coords={n} norm_sq={} bound_sq={}",
        opening.norm_sq, opening.bound_sq
    );
    println!("verify_hiding=true rejected=25/25");
    Ok(())
}

#[allow(dead_code)] // Also included as a module by spliff-cli's fleet_profile.
fn main() -> Result<()> {
    // Preserve the original CPU baselines, including PM60 for wide.
    run(|mode| match mode {
        "b4" => Ok(Some(Box::new(spliff_cpu::CpuEngine::new()))),
        _ => Ok(None),
    })
}

pub fn run(open: impl FnOnce(&str) -> Result<Option<Box<dyn FusedTableEngine>>>) -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if let [op, dir] = args.as_slice() {
        if op == "verify" {
            return verify(Path::new(dir));
        }
    }
    let [job, count, mode, tag, dir] = args.as_slice() else {
        return Err(
            "usage: folded_profile JOB COUNT (pm60|b4|wide) (1|2|3|4|layout) DIR | verify DIR"
                .into(),
        );
    };
    let n = count.parse()?;
    let prepare = Instant::now();
    let w = match job.as_str() {
        "fibonacci" | "ipv4" | "chacha20" | "mul_chain50" => rv64im::execute(job, n)?,
        "state_rollup" => rv64im::rollup::execute(rv64im::rollup::Chain::example(n)?)?.witness,
        "slh-dsa-64" | "leanxmss-blake3" | "leanxmss-sha256" => {
            let root = env::var_os("BATCH_DIR").ok_or("missing BATCH_DIR")?;
            pq_sigs::batch(job, Some(Path::new(&root)), Some(n))?
        }
        "rv64im" => rv64im::execute("sha256", n)?,
        "ml-dsa-44" => pq_sigs::batch(job, None, Some(n))?,
        _ => hashes::batch(hashes::Hash::parse(job)?, n, false)?,
    };
    println!("prepare_ms={:.3}", prepare.elapsed().as_secs_f64() * 1e3);
    let streams = w.streams();
    let rows: Vec<_> = streams.iter().map(|s| s.total_rows() as usize).collect();
    println!(
        "job={job} count={n} mode={mode} profile={tag} threads={} tables={} wires={} stmt_bytes={}",
        rayon::current_num_threads(),
        streams.len(),
        w.srel.tables[0].num_wires,
        w.statement.len()
    );
    let backend = open(mode)?;
    let engine = backend.as_deref();
    let b4 = match mode.as_str() {
        "b4" => true,
        "pm60" => false,
        // Match prove_folded_1024_with_engine before computing the PCS sizes.
        "wide" => {
            engine.is_some_and(|e| e.accelerated_b4()) && b4_folded::bundle_eligible(&w.srel, &rows)
        }
        _ => return Err("mode".into()),
    };
    let proof_columns = if b4 { 5 } else { 3 };
    println!(
        "selected={} columns={proof_columns}",
        engine.map_or("host", |e| e.name())
    );
    let fl = folded_layout(&w.srel, rows, &w.statement, mode == "wide", b4)?;
    println!(
        "k={} c={} yg={} z={} w0={} link_pads={} leaf={}",
        fl.k,
        fl.c_total,
        fl.ygz_total,
        fl.z_total,
        fl.w0_total,
        fl.link_pads,
        fl.terminal_rings()
    );
    let mut shape = Shape::new(fl.w0_total, true).ok_or("W0 exceeds PCS capacity")?;
    let mut reductions = 0;
    while !shape.leaf() {
        let lay = Layer::new(shape).ok_or("non-shrinking PCS layer")?;
        if tag == "layout" {
            println!(
                "digits={} block={} blocks={} stride={} next={}",
                shape.size, lay.r_blk, lay.m, lay.mp, lay.next.size
            );
        }
        reductions += 1;
        shape = lay.next;
    }
    let leaf = logup::Layout::new(shape);
    let images = shape.roots() * 64 * 4;
    let partials = leaf.partials() * 64 * 30;
    let roots = reductions * 2 * PCS_RANK * 64 * 4;
    println!(
        "leaf_digits={} columns={} reductions={reductions} leaf_image_bytes={images} partial_bytes={partials} layer_root_bytes={roots} leaf_rings={} logup_depth={}",
        leaf.digits, leaf.columns(), leaf.rings(), leaf.depth
    );
    let response_floor = |p: TerminalProfile| {
        let width = response_width(leaf.width(), p);
        width * 64 * (p.rice(proof_columns) as usize + 1) / 8
    };
    if tag == "layout" {
        for p in [
            TerminalProfile::CompactZk,
            TerminalProfile::ZeroAbortZk,
            TerminalProfile::StatisticalLhlZk,
            TerminalProfile::StatisticalLhlZk72,
        ] {
            println!("profile={p:?} rice_min_bytes={}", response_floor(p));
        }
        return Ok(());
    }
    let profile = TerminalProfile::from_tag(tag.parse()?).ok_or("profile")?;
    let bytes = w.srel.encode();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&bytes).ok_or("srel")?);
    let privacy = PrivacyMode::default();
    let start = Instant::now();
    let proof = match mode.as_str() {
        "b4" => prove_b4_standalone_with_engine(
            engine.ok_or("B4 requires an engine")?,
            &vk,
            &w.statement,
            &streams,
            privacy,
            profile,
        ),
        "wide" => match engine {
            Some(e) => spliff_prover::prove_folded_1024_with_engine(
                e,
                &vk,
                &w.statement,
                &streams,
                privacy,
                profile,
            ),
            None => folded::prove_folded_1024(&vk, &w.statement, &streams, profile),
        },
        _ => folded::prove_folded_standalone_with_engine(
            engine,
            &vk,
            &w.statement,
            &streams,
            privacy,
            profile,
        ),
    }
    .map_err(|e| format!("prove {e:?}"))?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let peak = fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines()
            .find(|s| s.starts_with("VmHWM:"))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()
    });
    println!(
        "prove_ms={ms:.3} bytes={} rss_kib={}{}",
        proof.len(),
        peak.unwrap_or_default(),
        times()
    );
    let p = SpliffProof::from_bytes(&proof).ok_or("proof")?;
    println!(
        "columns={} roots={} rounds={} response_bytes={} proof_kib={:.2}",
        p.columns,
        p.cascade_commitments.len(),
        p.sumcheck_rounds.len(),
        p.rice_response.len(),
        proof.len() as f64 / 1024.0
    );
    assert_eq!(p.columns, proof_columns);
    assert_eq!(p.tables.len(), fl.p_cnt.len());
    for (t, &panels) in p.tables.iter().zip(&fl.p_cnt) {
        assert_eq!(t.num_panels as usize, panels);
    }
    assert_eq!(p.profile, profile);
    assert!(!p.needs_replay());
    assert!(p.rice_response.len() >= response_floor(profile));
    let sumchecks = p.sumcheck_rounds.len() * 120 - partials;
    let other = proof.len() - images - partials - roots - sumchecks - p.rice_response.len();
    println!(
        "rice_min_bytes={} sumcheck_bytes_excluding_partials={sumchecks} other_bytes={other}",
        response_floor(profile)
    );
    fs::create_dir_all(dir)?;
    let dir = Path::new(dir);
    fs::write(dir.join("relation.srel"), bytes)?;
    fs::write(dir.join("statement.bin"), w.statement)?;
    fs::write(dir.join("proof.bin"), proof)?;
    Ok(())
}
