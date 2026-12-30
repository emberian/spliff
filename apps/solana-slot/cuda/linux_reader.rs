// Staged after the shared epoch registry generator. The Linux reader uses
// the same C++ opening, Rust ledger verifier and embedded public key format.
fn main() {
    compile_registry();
    let out = std::path::PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut b3 = cc::Build::new();
    b3.files(["projection_xof.c", "blake3.c", "blake3_dispatch.c", "blake3_portable.c"]);
    for name in ["sse2", "sse41", "avx2", "avx512"] {
        b3.file(format!("blake3_{name}_x86-64_unix.S"));
    }
    b3.compile("slot_b3");
    let mut native = cc::Build::new();
    native.cpp(true).include(".").std("c++20").flag("-march=native")
        .flag("-fopenmp").flag("-fno-strict-aliasing").warnings(false);
    let generator = out.join("public_keys");
    assert!(native.get_compiler().to_command()
        .arg("public_keys.cpp").arg(out.join("libslot_b3.a"))
        .args(["-lcrypto", "-o"]).arg(&generator).status().unwrap().success());
    assert!(std::process::Command::new(generator).current_dir(&out)
        .env("OMP_NUM_THREADS", "4").status().unwrap().success());
    cc::Build::new().include(&out).file("public_keys.S").compile("slot_public_keys");
    native.file("opening.cpp").compile("slot_opening");
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=crypto");
}
