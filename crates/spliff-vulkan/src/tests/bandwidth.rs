use super::*;

/// Measure effective transfer rates on the prover's actual memory types.
/// Fence each direction separately. The two device copies count both the
/// read and write traffic, while each PCIe transfer counts its payload once.
#[test]
#[ignore = "requires Vulkan hardware"]
fn arena_bandwidth() {
    use device::ARENA_WORDS as N;
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let mut gpu = device::Lease::new(&engine.gpu, PrivacyMode::ZkStructuralZeroSkip).unwrap();
    let aux = gpu.alloc(N as usize).unwrap();
    let mut host = vec![0; N as usize];
    for (i, word) in gpu.inputs(0..N).iter_mut().enumerate() {
        *word = (i as u32).wrapping_mul(0x9e3779b9);
    }
    let mut rates = [[0.0; 7]; 4];
    let gb = f64::from(N) * 4e-9;
    for i in 0..7 {
        let start = Instant::now();
        gpu.begin(0..N, 0..0).unwrap();
        gpu.stamp(1);
        gpu.finish(0..0).unwrap();
        rates[0][i] = gb / start.elapsed().as_secs_f64();

        let start = Instant::now();
        gpu.begin(0..0, 0..0).unwrap();
        gpu.stamp(1);
        gpu.store(&aux, 0, 0..N);
        gpu.load(&aux, 0..N, 0);
        gpu.finish(0..0).unwrap();
        rates[1][i] = gb * 4.0 / start.elapsed().as_secs_f64();

        gpu.inputs(0..N).fill(0);
        let start = Instant::now();
        gpu.begin(0..0, 0..0).unwrap();
        gpu.stamp(1);
        gpu.finish(0..N).unwrap();
        rates[2][i] = gb / start.elapsed().as_secs_f64();

        let start = Instant::now();
        host.copy_from_slice(gpu.read(0..N));
        std::hint::black_box(&host);
        rates[3][i] = gb / start.elapsed().as_secs_f64();
    }
    for (i, word) in host.into_iter().enumerate() {
        assert_eq!(word, (i as u32).wrapping_mul(0x9e3779b9));
    }
    for (label, mut samples) in ["upload", "device_copy", "readback", "mapped_to_host"]
        .into_iter()
        .zip(rates)
    {
        samples.sort_unstable_by(f64::total_cmp);
        eprintln!("{label} 192 MiB median {:.2} GB/s", samples[3]);
    }
}

/// Exercise the entire panel pipeline with the resident projection height.
/// Replay receipts always use the protocol's 256 masks. This measurement
/// uses independent masks and never returns a receipt.
#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "65,536 rows per hash on Vulkan hardware"]
fn panel_bin1_768() {
    use spliff_apps::hashes::{batch, Hash};
    use spliff_prover::stage1::BIN1_R;
    const ROWS: usize = 65536;
    let engine = VulkanRdnaEngine::try_new().unwrap();
    for hash in [Hash::Sha256, Hash::Blake3, Hash::Keccak] {
        let work = batch(hash, ROWS, false).unwrap();
        let spec = &work.srel.tables[0];
        let input = work.streams()[0];
        let seed = work.srel.vk_digest();
        let start = Instant::now();
        let (pack, k) = b4::layout(spec.num_wires as usize).unwrap();
        let stride = (pack * spec.num_wires as usize).div_ceil(256) * 8;
        let mut masks = Vec::with_capacity(2 * stride * BIN1_R);
        for i in 0..3 {
            let mut key = seed;
            key[0] ^= i;
            masks.extend(replay_masks(&key, stride));
        }
        assert_eq!(masks.len(), 2 * stride * BIN1_R);
        let mut plan = make_plan(Program::new(spec).unwrap(), k, pack, &masks).unwrap();
        let mut digest = digest::Digest::new(seed);
        let mut gpu = device::Lease::new(&engine.gpu, PrivacyMode::default()).unwrap();
        let panels = ROWS.div_ceil(pack * k);
        for first in (0..panels).step_by(plan.batch_size) {
            let end = (first + plan.batch_size).min(panels);
            let (inputs, jobs) =
                replay_batch(spec, input, ROWS as u64, &seed, pack * k, first..end);
            plan.prepare(&mut gpu, inputs, true).unwrap();
            let (_, out) = plan
                .run(
                    &mut gpu,
                    &jobs,
                    first == 0,
                    Binding::Transcript(&mut digest, end == panels),
                )
                .unwrap();
            if end == panels {
                std::hint::black_box(panel::unpack(out, pack * spec.num_wires as usize));
            }
        }
        let root = digest.finish();
        eprintln!(
            "{hash:?} rows={ROWS} bin1={BIN1_R} panels={panels} stage1_ms={:.3} root={}",
            start.elapsed().as_secs_f64() * 1e3,
            blake3::Hash::from(root)
        );
    }
}
