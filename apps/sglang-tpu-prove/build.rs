//! Builds the R36 opening (shared with the sparkprove app) and BLAKE3 for the
//! host. No Metal source is compiled: `src/backend.rs` provides that ABI.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(mut c: Command) {
    let shown = format!("{c:?}");
    let status = c
        .status()
        .unwrap_or_else(|e| panic!("cannot start {shown}: {e}"));
    assert!(status.success(), "failed: {shown}");
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let apple = os == "macos";
    let arm = arch == "aarch64";
    let cc = env::var("CC").unwrap_or_else(|_| if apple { "clang" } else { "cc" }.into());
    let cxx = env::var("CXX").unwrap_or_else(|_| if apple { "clang++" } else { "c++" }.into());

    let app = "../sparkprove-zkml";
    let headers = "../../prover/libspliff/include";
    let b3 = "../../third_party/blake3";
    for path in [
        format!("{app}/csrc/cap.cpp"),
        format!("{headers}/spliff"),
        "../../prover/wire_domains.h".into(),
        b3.into(),
        "csrc".into(),
    ] {
        println!("cargo:rerun-if-changed={path}");
    }

    // The Rust blake3 crate links its own copies of these kernels.
    let renames = [
        "compress_in_place_portable",
        "compress_xof_portable",
        "hash_many_portable",
        "hash_many_neon",
    ];
    // A translated x86-64 build on Apple hardware must not probe the host CPU.
    let tune: &[&str] = match (arm, apple) {
        (true, _) => &["-mcpu=native"],
        (false, true) => &["-msse4.2", "-maes"],
        (false, false) => &["-march=native", "-maes"],
    };

    let mut sources = vec![
        (format!("{app}/csrc/cap.cpp"), true),
        (format!("{b3}/blake3.c"), false),
        (format!("{b3}/blake3_dispatch.c"), false),
        (format!("{b3}/blake3_portable.c"), false),
        ("csrc/host.c".to_string(), false),
    ];
    if arm {
        sources.push((format!("{b3}/blake3_neon.c"), false));
    }
    let mut objects = vec![];
    for (i, (source, is_cxx)) in sources.iter().enumerate() {
        let obj = out.join(format!("unit{i}.o"));
        let mut c = Command::new(if *is_cxx { &cxx } else { &cc });
        if *is_cxx {
            c.args(["-std=c++20", "-I", headers, "-Wall", "-Wextra"]);
            c.arg("-Wno-unused-parameter");
            if !arm {
                c.args(["-I", "csrc/compat"]);
            }
        } else if !arm {
            // Portable BLAKE3 only: the SIMD kernels would collide with the crate's.
            for isa in ["SSE2", "SSE41", "AVX2", "AVX512"] {
                c.arg(format!("-DBLAKE3_NO_{isa}"));
            }
        }
        for name in renames {
            c.arg(format!("-Dblake3_{name}=spark_blake3_{name}"));
        }
        c.args(tune);
        c.args(["-O3", "-fPIC", "-c", source, "-o"]).arg(&obj);
        run(c);
        objects.push(obj);
    }
    let lib = out.join("libspliff_host.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib).args(&objects);
    run(ar);

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=spliff_host");
    if apple {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=dl");
    }
}
