//! Explicit compact Stage 1. No proof relation is inferred from this layout.
#[cfg(target_os = "macos")]
#[path = "support/compact.rs"]
mod support;

#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use spliff_metal::{CompactHash, MetalAmxEngine};
    let hash = CompactHash::Sha256;
    let rows = std::env::args()
        .nth(1)
        .map_or(Ok(65536), |x| x.parse::<usize>().map_err(|e| e.to_string()))?;
    if !(1..=65536).contains(&rows) {
        return Err("use 1 to 65536 rows".into());
    }
    let engine = MetalAmxEngine::try_new()?;
    let input = support::input(hash, rows);
    let run = || engine.compact_stage1(hash, &input, &[7; 32]);
    let reference = run()?;
    let got = run()?;
    assert_eq!(
        reference.panel_commitments_digest,
        got.panel_commitments_digest
    );
    assert!(reference.folded_z == got.folded_z && reference.folded_b4_cm == got.folded_b4_cm);
    support::verify_folded_b4(&got);
    println!("{hash:?} rows={rows} wires={} K=128 panels={} trace_ms={:.3} stage1_ms={:.3} digest={:02x?}",
         hash.dimensions().0,got.num_panels,got.telemetry.trace_ms,got.telemetry.stage1_fused_ms,got.panel_commitments_digest);
    Ok(())
}
#[cfg(not(target_os = "macos"))]
fn main() -> Result<(), String> {
    Err("This example requires macOS with Metal 4.".into())
}
