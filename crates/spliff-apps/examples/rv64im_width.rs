//! Measure physical wires on active rows and after rounding each table to K=128.
//! With image paths after the count, also prove and verify every supplied image.
use spliff_apps::{
    rv64im::{self, rollup},
    Result, Witness,
};
fn report(guest: &str, n: usize, w: &Witness) {
    let mut active = 0;
    let mut padded = 0;
    let mut tables = Vec::new();
    for (t, s) in w.srel.tables.iter().zip(w.streams()) {
        let rows = s.total_rows() as usize;
        active += rows * t.num_wires as usize;
        padded += rows.next_multiple_of(128) * t.num_wires as usize;
        tables.push(format!("{}={}x{}", t.name, rows, t.num_wires));
    }
    println!(
        "{guest} {n} {:.2} {:.2} {}",
        active as f64 / n as f64,
        padded as f64 / n as f64,
        tables.join(" ")
    );
}

fn main() -> Result<()> {
    let n = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(65536);
    let images: Vec<_> = std::env::args().skip(2).collect();
    if !images.is_empty() {
        let engine = spliff_cpu::CpuEngine::new();
        for path in images {
            let code = std::fs::read(&path)?;
            let w = rv64im::execute_image(&code, n)?;
            report(&path, n, &w);
            let mut receipt = spliff_prover::try_prove_relation(
                &engine,
                &w.srel,
                &w.statement,
                &w.streams(),
                spliff_core::PrivacyMode::default(),
            )
            .map_err(|e| format!("proof for {path}: {e:?}"))?;
            let vk = rv64im::image_verifier(&code, n, &w.statement, &receipt)?;
            assert!(vk.verify(&w.statement, &receipt), "{path}");
            let mid = receipt.len() / 2;
            receipt[mid] ^= 1;
            assert!(!vk.verify(&w.statement, &receipt), "{path} mutation");
            println!(
                "{path} verified {} bytes and rejected a mutated receipt",
                receipt.len()
            );
        }
        return Ok(());
    }
    for &g in rv64im::RETIREMENT_GUESTS {
        report(g, n, &rv64im::execute(g, n)?);
    }
    let chain = rollup::execute(rollup::Chain::example(128)?)?;
    report("state_rollup", chain.retirements, &chain.witness);
    Ok(())
}
