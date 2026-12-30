//! Reproducible end-to-end Stage 1 microbenchmark. Run the release
//! executable with RAYON_NUM_THREADS=1 for per-core measurements.
mod support;
fn main() {
    support::run(&spliff_cpu::CpuEngine::new());
}
