// Portable replay has no dependency on the Metal prover or reader.
fn main() {
    for file in [
        "lt_hash.h",
        "build/lt",
        "native.hpp",
        "mul384.hpp",
        "pairing.cpp",
        "pairing.hpp",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    let mut c = cc::Build::new();
    for arch in ["AVX512", "AVX2", "SSE41", "SSE2"] {
        c.define(format!("BLAKE3_NO_{arch}").as_str(), "1");
    }
    c.include("build/lt")
        .define("BLAKE3_USE_NEON", "0")
        .files(
            ["blake3", "slot_lt_dispatch", "slot_lt_portable"].map(|n| format!("build/lt/{n}.c")),
        )
        .compile("slot_lt");
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .flag("-O3")
        .include("build/blst-0.3.16/blst/bindings")
        .file("pairing.cpp")
        .compile("slot_pairing");
    println!("cargo:rustc-link-lib=gmp");
    println!("cargo:rustc-link-lib=lz4");
}
