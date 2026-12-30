//! Explicit compact Stage 1. No proof relation is inferred from this layout.
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use spliff_metal::{CompactHash, MetalAmxEngine};
    let engine = MetalAmxEngine::try_new()?;
    let hash = CompactHash::Sha256;
    let rows = std::env::args()
        .nth(1)
        .map_or(Ok(65536), |x| x.parse::<usize>().map_err(|e| e.to_string()))?;
    if !(1..=65536).contains(&rows) {
        return Err("use 1 to 65536 rows".into());
    }
    let input = (0..rows * hash.input_words())
        .map(|i| {
            (i as u32 + 1)
                .wrapping_mul(0x9e3779b9)
                .rotate_left((i % 31) as u32)
        })
        .collect::<Vec<_>>();
    let run = || engine.compact_stage1(hash, &input, &[7; 32]);
    let reference = run()?;
    let got = run()?;
    assert_eq!(
        reference.panel_commitments_digest,
        got.panel_commitments_digest
    );
    assert!(reference.folded_z == got.folded_z && reference.folded_b4_cm == got.folded_b4_cm);
    // Recommit the signed integer fold directly. The two-digit quotient
    // limit of the small direct proof does not apply to this stage.
    use spliff_core::{
        b4::{key, transform, PRIMES},
        field::B4_RANK,
        B4Ring,
    };
    let mut check = [B4Ring::default(); B4_RANK];
    let key = key(got.folded_z.len().div_ceil(256));
    for (block, keys) in got.folded_z.chunks(256).zip(key.chunks_exact(B4_RANK)) {
        let mut values = B4Ring::default();
        for (i, &x) in block.iter().enumerate() {
            values.p1[i] = i64::from(x).rem_euclid(i64::from(PRIMES[0])) as u32;
            values.p2[i] = i64::from(x).rem_euclid(i64::from(PRIMES[1])) as u32;
        }
        transform(&mut values, false);
        for (out, k) in check.iter_mut().zip(keys) {
            for (dst, a, b, p) in [
                (&mut out.p1, &values.p1, &k.p1, PRIMES[0]),
                (&mut out.p2, &values.p2, &k.p2, PRIMES[1]),
            ] {
                for i in 0..256 {
                    dst[i] = ((u64::from(dst[i]) + u64::from(a[i]) * u64::from(b[i]))
                        % u64::from(p)) as u32;
                }
            }
        }
    }
    assert!(got.folded_b4_cm == check);
    println!("{hash:?} rows={rows} wires={} K=128 panels={} trace_ms={:.3} stage1_ms={:.3} digest={:02x?}",
         hash.dimensions().0,got.num_panels,got.telemetry.trace_ms,got.telemetry.stage1_fused_ms,got.panel_commitments_digest);
    Ok(())
}
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This example requires macOS with Metal 4.")
}
