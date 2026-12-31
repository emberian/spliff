//! Direct compact inputs to folded Stage 1. The field/protocol closure and
//! proof verifier are intentionally outside this microbenchmark.
use spliff_cuda::{CompactHash, CudaAmpereEngine};
use std::time::Instant;
fn main() -> Result<(), String> {
    use CompactHash::*;
    let env = |key: &str, def| {
        std::env::var(key).map_or(Ok(def), |v| v.parse::<usize>().map_err(|e| e.to_string()))
    };
    let runs = env("RUNS", 5)?;
    if runs == 0 || runs.is_multiple_of(2) {
        return Err("use an odd, positive RUNS".into());
    }
    let k = env("K", 128)?;
    let engine = CudaAmpereEngine::try_new()?;
    println!("hash,rows,wires,k,panels,trace_ms,bmma_ms,b4_ms,fold_ms,digest_ms,wall_ms,upload_bytes,dtoh_bytes,stream_syncs,event_syncs,estimated_witness_bytes");
    for (hash, n) in [
        (Sha256, 16384),
        (Sha256, 65536),
        (Blake3, 16384),
        (Blake3, 65536),
        (Simon128, 65536),
        (Keccak, 65536),
    ] {
        let mut input = vec![0u32; hash.input_words() * n];
        let mut stream = blake3::Hasher::new_keyed(&[42; 32]).finalize_xof();
        for row in input.chunks_exact_mut(hash.input_words()) {
            let mut bytes = [0u8; 200];
            stream.fill(&mut bytes[..row.len() * 4]);
            for (x, b) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                *x = u32::from_le_bytes(b.try_into().unwrap());
            }
            if matches!(hash, Sha256 | Blake3) {
                row[..8].copy_from_slice(&[
                    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                    0x1f83d9ab, 0x5be0cd19,
                ]);
            }
        }
        let mut samples = [const { Vec::new() }; 6];
        let baseline = engine.compact_stage1(hash, &input, &[7; 32], k)?;
        for _ in 0..runs {
            let begin = Instant::now();
            let result = engine.compact_stage1(hash, &input, &[7; 32], k)?;
            let wall = begin.elapsed().as_secs_f64() * 1000.0;
            let t = engine.last_times();
            assert_eq!(
                baseline.panel_commitments_digest,
                result.panel_commitments_digest
            );
            assert_eq!(baseline.folded_z, result.folded_z);
            assert_eq!(baseline.folded_b4_cm, result.folded_b4_cm);
            for (set, v) in samples.iter_mut().zip([
                t.trace_ms,
                t.gram_bin1_ms,
                t.b4_ms,
                t.fold_ms,
                t.digest_ms,
                wall,
            ]) {
                set.push(v);
            }
        }
        print!(
            "{hash:?},{n},{},{k},{}",
            hash.dimensions().0,
            baseline.num_panels
        );
        for mut sample in samples {
            sample.sort_by(f64::total_cmp);
            print!(",{:.6}", sample[runs / 2]);
        }
        println!(
            ",{},{},{},{},{}",
            engine.last_times().upload_bytes,
            engine.last_times().download_bytes,
            engine.last_times().stream_syncs,
            engine.last_times().event_syncs,
            baseline.telemetry.estimated_dram_bytes_moved
        );
    }
    Ok(())
}
