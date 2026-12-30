use std::env;
#[allow(dead_code)]
mod epoch;

// The pinned SOLCAP01 epoch table is a verifier parameter. Validate every
// compressed key once. Precompute the possible sums for each rank nibble.
fn compile_registry() {
    use epoch::*;
    use sha2::{Digest, Sha256};
    use std::{collections::HashSet, fs, path::PathBuf};
    println!("cargo:rerun-if-changed=epoch.rs");
    println!("cargo:rerun-if-changed=epoch-1117.bin");
    let raw = include_bytes!("epoch-1117.bin");
    assert_eq!(raw.len(), VOTERS * 121);
    let root = Sha256::new()
        .chain_update(b"solcap/epoch-voters/v1")
        .chain_update(EPOCH.to_le_bytes())
        .chain_update(VERSION.to_le_bytes())
        .chain_update((VOTERS as u32).to_le_bytes())
        .chain_update(raw)
        .finalize();
    assert_eq!(hex::encode(root), REGISTRY);
    let mut votes = HashSet::new();
    let mut identities = HashSet::new();
    let mut keys = HashSet::new();
    let mut ranked = Vec::new();
    for r in raw.chunks_exact(121) {
        let stake = u64::from_le_bytes(r[64..72].try_into().unwrap());
        let k = &r[72..120];
        assert!(
            stake > 0
                && r[120] == 1
                && votes.insert(&r[..32])
                && identities.insert(&r[32..64])
                && keys.insert(k)
        );
        let pk = blst::min_pk::PublicKey::key_validate(k).expect("epoch G1 key");
        assert_eq!(pk.to_bytes(), k);
        ranked.push((std::cmp::Reverse(stake), k, pk.serialize()));
    }
    ranked.sort_unstable();
    let mut table = Vec::new();
    // The 644 ranks form 161 groups of four. The zero nibble adds
    // neither stake nor points and needs no entry.
    assert_eq!(VOTERS % 4, 0);
    for group in ranked.chunks_exact(4) {
        for nibble in 1..16 {
            let mut stake = 0u64;
            let mut keys = Vec::new();
            for (i, (weight, _, pk)) in group.iter().enumerate() {
                if nibble & (1 << i) != 0 {
                    stake = stake.checked_add(weight.0).unwrap();
                    keys.push(blst::min_pk::PublicKey::deserialize(pk).unwrap());
                }
            }
            let refs = keys.iter().collect::<Vec<_>>();
            let sum = blst::min_pk::AggregatePublicKey::aggregate(&refs, false).unwrap();
            table.extend(stake.to_le_bytes());
            table.extend(sum.to_public_key().serialize());
        }
    }
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ranked.bin"),
        table,
    )
    .unwrap();
}

// Embed public CRS rows in the reader. The writer still expands from
// the public seed, so cross-backend tests exercise the table contents.
fn compile_public_keys() {
    use std::{path::PathBuf, process::Command};
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compiler = cc::Build::new().cpp(true).get_compiler();
    let build = compiler
        .to_command()
        .args([
            "-std=c++20",
            "-O3",
            "-mcpu=native",
            "-Ibuild",
            "-I../../prover/libspliff/include",
        ])
        .arg("public_keys.cpp")
        .arg(out.join("libslot_b3.a"))
        .arg("-o")
        .arg(out.join("public_keys"))
        .status()
        .unwrap();
    assert!(build.success());
    assert!(Command::new(out.join("public_keys"))
        .current_dir(&out)
        .status()
        .unwrap()
        .success());
    cc::Build::new()
        .include(&out)
        .file("public_keys.S")
        .compile("slot_public_keys");
}

fn main() {
    compile_registry();
    let gmp = env::var("GMP_PREFIX").unwrap_or_else(|_| "/opt/homebrew/opt/gmp".to_string());
    println!("cargo:rerun-if-env-changed=GMP_PREFIX");
    for f in [
        "native.hpp",
        "device.hpp",
        "device_cone.hpp",
        "packed.hpp",
        "bridge.hpp",
        "byte_pair.hpp",
        "lookup.hpp",
        "memory_adjoint.hpp",
        "memory_witness.hpp",
        "memory_rows.hpp",
        "packed_commit.hpp",
        "bridge_row.hpp",
        "opening.cpp",
        "slot_layout.hpp",
        "shred.hpp",
        "shred_row.hpp",
        "shred_witness.hpp",
        "poh.hpp",
        "poh_row.hpp",
        "poh_witness.hpp",
        "muldiv.hpp",
        "product_sum.hpp",
        "edwards_rows.hpp",
        "edwards_witness.hpp",
        "edwards_adjoint.hpp",
        "muldiv_witness.hpp",
        "muldiv_row.hpp",
        "slot_outer.hpp",
        "execution_rows.hpp",
        "execution_witness.hpp",
        "execution_adjoint.hpp",
        "layer.hpp",
        "block36.hpp",
        "outer.mm",
        "build/tmp/cdt.inc",
        "slot_cascade.hpp",
        "slot_linear.hpp",
        "tucked.hpp",
        "cap_metal.hpp",
        "public_keys.cpp",
        "projection_xof.c",
        "../../third_party/blake3/blake3_neon.c",
        "public_keys.S",
        "build/compact36.hpp",
        "../../prover/wire_domains.h",
        "../../prover/libspliff/include/spliff/outer_pcs.hpp",
        "../../prover/libspliff/include/spliff/protocol.hpp",
        "../../prover/libspliff/include/spliff/scratch_table.hpp",
        "../../prover/libspliff/include/spliff/cascade_tie.hpp",
        "../../prover/libspliff/include/spliff/libspliff.hpp",
        "../../prover/apple-metal/split.hpp",
        "../../prover/apple-metal/paired.hpp",
        "../../prover/apple-metal/ring.hpp",
        "../../prover/apple-metal/opening.hpp",
        "../../prover/apple-metal/contract.hpp",
        "../../prover/apple-metal/adjoint.hpp",
        "../../prover/apple-metal/engines_paired.hpp",
        "../../prover/apple-metal/statement.hpp",
        "noise.hpp",
        "build/cdt.inc",
        "lt_hash.h",
        "build/staged",
        "mul384.hpp",
        "pairing.hpp",
        "pairing.cpp",
        "main.mm",
        "arithmetic.hpp",
        "edwards.hpp",
        "account_gkr.hpp",
        "accelerate.hpp",
        "../../prover/libspliff/include/spliff/cone.hpp",
        "../../prover/libspliff/include/spliff/common.hpp",
        "../../prover/libspliff/include/spliff/zk_gaussian.hpp",
        "../../prover/libspliff/include/spliff/stage1.hpp",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
    cc::Build::new()
        .include("../../third_party/blake3")
        .define("BLAKE3_USE_NEON", "1")
        .define("blake3_compress_in_place_portable", "slot_b3_portable")
        .files(
            ["blake3", "blake3_dispatch", "blake3_portable"]
            .map(|n| format!("../../third_party/blake3/{n}.c")),
        )
        .file("projection_xof.c")
        .compile("slot_b3");
    cc::Build::new()
        .include("build/lt")
        .define("BLAKE3_USE_NEON", "0")
        .files(
            ["blake3", "slot_lt_dispatch", "slot_lt_portable"].map(|n| format!("build/lt/{n}.c")),
        )
        .compile("slot_lt");
    compile_public_keys();
    // Compile the independent native translation units concurrently.
    std::thread::scope(|scope| {
        for source in ["pairing.cpp", "main.mm", "opening.cpp", "outer.mm"] {
            let gmp = &gmp;
            scope.spawn(move || {
                cc::Build::new()
                    .cpp(true)
                    .flag("-std=c++20")
                    .flag("-mcpu=native")
                    .flag("-fno-strict-aliasing")
                    .flag("-fobjc-arc")
                    .flag("-Wno-deprecated-literal-operator")
                    .include(format!("{gmp}/include"))
                    .include("build")
                    .include("build/blst-0.3.16/blst/bindings")
                    .include("../../prover/libspliff/include")
                    .file(source)
                    .compile(&format!("slot_{}", source.split_once('.').unwrap().0));
            });
        }
    });
    println!("cargo:rustc-link-search=native={gmp}/lib");
    for name in [
        "-lgmpxx",
        "-lgmp",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
    ] {
        println!("cargo:rustc-link-arg-bin=prove_slot={name}");
    }
}
