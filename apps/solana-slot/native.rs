//! The synchronous Metal job borrows buffers from this process only.
use super::*;
use std::ffi::{c_char, CString};
use std::os::fd::AsRawFd;

pub enum Mode<'a> {
    Prove,
    Pack,
    Export(&'a fs::File),
}

#[repr(C)]
struct Job {
    wide: *const finality::Wide,
    products: usize,
    quorum: *const [u64; 8],
    quorum_n: usize,
    fees: *const [u64; 4],
    fee_rows: usize,
    traces: *const [solana_sbpf::witness::View; 3],
    traces_n: usize,
    rom: *const u8,
    rom_n: usize,
    points: *const [u8; 33],
    points_n: usize,
    ports: *const [u32; 10],
    ports_n: usize,
    sha: *const [u32; 32],
    sha_n: usize,
    lt: *const [u64; 4],
    lt_n: usize,
    b3: *const [u32; 48],
    b3_n: usize,
    privs: *const u8,
    priv_n: usize,
    paths: *const [u8; 81],
    paths_n: usize,
    packets: *const u8,
    poh: *const [u8; 64],
    poh_n: usize,
    claim: *const wire::Claim,
    counters: *const u32,
    proof: *mut u8,
    capacity: usize,
    fault: *const c_char,
    self_check: bool,
    pack_only: bool,
    export_fd: i32,
}
#[repr(C)]
#[derive(Default)]
struct Metrics {
    alu: u64,
    shift: u64,
    muldiv: u64,
    endian: u64,
    bits: u64,
    rounds: u64,
    stage_ms: f64,
    cone_ms: f64,
    lookups: u64,
    distinct: u64,
    proof_bytes: usize,
    opening_ms: f64,
}
extern "C" {
    fn slot_check(job: *const Job, metrics: *mut Metrics) -> bool;
}
pub fn check(
    stats: &execution::Stats,
    arith: &finality::Arithmetic,
    records: &ledger::Entries,
    packets: &[u8],
    claim: &wire::Claim,
    proof: &mut Vec<u8>,
    mode: Mode<'_>,
    mutation: &str,
    self_check: bool,
) -> serde_json::Value {
    let mut points = stats.pda.clone();
    for tx in &records.txs {
        for (i, sig) in tx.signatures.iter().enumerate() {
            for bytes in [
                tx.message.static_account_keys()[i].as_ref(),
                &sig.as_ref()[..32],
            ] {
                let mut point = [0; 33];
                point[..32].copy_from_slice(bytes);
                point[32] = 1;
                points.push(point);
            }
        }
    }
    let fault = CString::new(mutation).unwrap();
    let sha = ledger::take_rows();
    let paths = ledger::take_paths();
    let traces: Vec<_> = stats
        .traces
        .iter()
        .map(|t| [t.fetched.view(), t.arithmetic.view(), t.accesses.view()])
        .collect();
    assert_eq!(stats.counters.len(), records.txs.len());
    assert_eq!(
        packets.len(),
        1205 * if claim.count == 557 { 768 } else { 896 }
    );
    let job = Job {
        pack_only: !matches!(mode, Mode::Prove),
        export_fd: match mode {
            Mode::Export(file) => file.as_raw_fd(),
            _ => -1,
        },
        packets: packets.as_ptr(),
        poh: records.poh_inputs.as_ptr(),
        poh_n: records.poh_inputs.len(),
        wide: arith.wide.as_ptr(),
        products: arith.wide.len(),
        quorum: arith.quorum.as_ptr(),
        quorum_n: arith.quorum.len(),
        fees: stats.fees.as_ptr(),
        fee_rows: stats.fees.len(),
        traces: traces.as_ptr(),
        traces_n: traces.len(),
        rom: stats.rom.as_ptr(),
        rom_n: stats.rom.len(),
        points: points.as_ptr(),
        points_n: points.len(),
        ports: stats.ports.as_ptr(),
        ports_n: stats.ports.len(),
        sha: sha.as_ptr(),
        sha_n: sha.len(),
        lt: stats.lt.as_ptr(),
        lt_n: stats.lt.len(),
        b3: stats.b3.as_ptr(),
        b3_n: stats.b3.len(),
        privs: stats.privileges.as_ptr(),
        priv_n: stats.privileges.len(),
        paths: paths.as_ptr(),
        paths_n: paths.len(),
        claim,
        counters: stats.counters.as_ptr(),
        proof: proof.as_mut_ptr(),
        capacity: proof.len(),
        fault: fault.as_ptr(),
        self_check,
    };
    let mut m = Metrics::default();
    // Both sides use fixed-width contiguous arrays. No pointer is retained.
    assert!(
        unsafe { slot_check(&job, &mut m) },
        "native witness rejected"
    );
    assert_eq!(
        m.alu + m.shift + m.muldiv + m.endian,
        stats.arithmetic as u64
    );
    assert!(m.proof_bytes <= proof.len());
    proof.truncate(m.proof_bytes);
    if matches!(mode, Mode::Prove) && !proof.is_empty() {
        assert!(
            wire::valid_size(proof, proof.len()),
            "native terminal profile"
        );
    }
    json!({"self_check":self_check,"opening_ms":m.opening_ms,"fee_rows":job.fee_rows,"quorum_rows":job.quorum_n,"blake3_quarter_rounds":stats.b3.len()*56,"sha_compressions":sha.len(),"lt_delta":stats.lt.len(),"privilege_checks":job.priv_n,"shred_path_steps":job.paths_n,"alu":m.alu,"shift":m.shift,"muldiv":m.muldiv,"endian":m.endian,"packed_bits":m.bits,
        "sumcheck_rounds":m.rounds,"account_ports":job.ports_n,"metal_stage_ms":m.stage_ms,"device_checks_ms":m.cone_ms,"byte_lookups":m.lookups,"byte_pairs":m.distinct})
}
