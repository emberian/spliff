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
