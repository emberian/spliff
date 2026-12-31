//! Count the active rows, generate a standalone fixture or test a saved receipt.
//! Use the linked B4 layout for the full slot. Supply trusted digests for verification.
use spliff_apps::{
    solana_slot::{capture, capture_verifier, sbpf_vm, CaptureExpectation},
    Result, Witness,
};
use spliff_core::{BitSliceOp, PrivacyMode, SrelBundle, TerminalProfile};
use spliff_verify::VerifierKey;
use std::{env, fs, path::Path, time::Instant};

const PROFILE: TerminalProfile = TerminalProfile::ZeroAbortZk;

fn counts(w: &Witness) {
    let mut total = [0u64; 4];
    println!("table,rows,wires_per_row,equations_per_row,and_ops_per_row,products_per_row");
    for (t, stream) in w.srel.tables.iter().zip(w.streams()) {
        let n = stream.total_rows();
        let counts = [
            u64::from(t.num_wires),
            t.constraints.len() as u64,
            t.forward_schedule
                .iter()
                .filter(|op| matches!(op, BitSliceOp::And { .. }))
                .count() as u64,
            t.constraints
                .iter()
                .filter(|r| r.mul_pair.is_some() || r.bilinear().is_some())
                .count() as u64,
        ];
        let [wires, equations, ands, products] = counts;
        println!("{},{n},{wires},{equations},{ands},{products}", t.name);
        for (sum, c) in total.iter_mut().zip(counts) {
            *sum += n * c;
        }
    }
    let [wires, equations, ands, products] = total;
    println!("wires={wires} equations={equations} and_ops={ands} products={products}");
}

fn verify(dir: &Path, expected: &str, claim: &[String]) -> Result<()> {
    let vk_digest = *blake3::Hash::from_hex(expected)?.as_bytes();
    let relation = fs::read(dir.join("relation.srel"))?;
    let mut statement = fs::read(dir.join("statement.bin"))?;
    let mut proof = fs::read(dir.join("proof.bin"))?;
    if blake3::hash(&relation).as_bytes() != &vk_digest {
        return Err("unexpected verification key".into());
    }
    let s = SrelBundle::decode(&relation).ok_or("invalid relation")?;
    let vk = match claim {
        [slot, pre] => capture_verifier(
            s,
            &statement,
            CaptureExpectation {
                slot: slot.parse()?,
                vk_digest,
                pre_lattice_digest: *blake3::Hash::from_hex(pre)?.as_bytes(),
            },
        )?,
        [] if !s.name.starts_with("solana/")
            && !s.tables.iter().any(|t| t.name == "solana_block") =>
        {
            VerifierKey::from_srel(s)
        }
        _ => return Err("slot verification requires SLOT PRE_LATTICE_HEX".into()),
    };
    let start = Instant::now();
    assert!(vk.verify_hiding(&statement, &proof, PROFILE));
    println!("verify_ms={:.3}", start.elapsed().as_secs_f64() * 1000.);
    for i in 0..25 {
        let j = i * (proof.len() - 1) / 24;
        proof[j] ^= 1 << (i % 8);
        assert!(
            !vk.verify_hiding(&statement, &proof, PROFILE),
            "accepted mutation {i}"
        );
        proof[j] ^= 1 << (i % 8);
    }
    statement[0] ^= 1;
    assert!(!vk.verify_hiding(&statement, &proof, PROFILE));
    statement[0] ^= 1;
    assert!(vk.verify_hiding(&statement, &proof, PROFILE));
    println!("rejected_proof=25/25 rejected_statement=1/1");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let [cmd, dir, expected, claim @ ..] = args.as_slice() {
        if cmd == "verify" {
            return verify(Path::new(dir), expected, claim);
        }
    }
    let [workload, arg, out @ ..] = args.as_slice() else {
        return Err("expected (slot|transfer) SLOT [DIR], text-v3 FILE [DIR] or verify DIR VK_HEX [SLOT PRE_LATTICE_HEX]".into());
    };
    let root = || {
        env::var_os("SOLCAP_DIR")
            .map(std::path::PathBuf::from)
            .ok_or("set SOLCAP_DIR")
    };
    let w = match workload.as_str() {
        "slot" => capture(&root()?, arg.parse()?)?,
        "transfer" => {
            let slot: u64 = arg.parse()?;
            let sidecar = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("fixtures/solana/spl-{slot}.json"));
            sbpf_vm::capture_transfer(&root()?, slot, &sidecar)?
        }
        "text-v3" => sbpf_vm::execute(&fs::read(arg)?, sbpf_vm::Version::V3, 65536)?,
        _ => return Err("unknown workload".into()),
    };
    counts(&w);
    let dir = match out {
        [] => return Ok(()),
        [path] => Path::new(path),
        _ => return Err("expected one output directory".into()),
    };
    fs::create_dir(dir)?;
    let vk = VerifierKey::from_srel(w.srel.clone());
    let start = Instant::now();
    let proof = if workload == "slot" {
        spliff_prover::prove_b4_standalone_with_engine(
            &spliff_cpu::CpuEngine::new(),
            &vk,
            &w.statement,
            &w.streams(),
            PrivacyMode::default(),
            PROFILE,
        )
    } else {
        let engine = spliff_cpu::composite::CompositeEngine::new(rayon::current_num_threads());
        spliff_prover::try_prove_relation_with_profile(
            &engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            PROFILE,
        )
    }
    .map_err(|e| format!("proof failed {e:?}"))?;
    println!(
        "prove_ms={:.3} bytes={}",
        start.elapsed().as_secs_f64() * 1000.,
        proof.len()
    );
    assert!(vk.verify_hiding(&w.statement, &proof, PROFILE));
    fs::write(dir.join("relation.srel"), w.srel.encode())?;
    fs::write(dir.join("statement.bin"), w.statement)?;
    fs::write(dir.join("proof.bin"), proof)?;
    Ok(())
}
