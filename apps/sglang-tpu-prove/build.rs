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
    adapt_protocol(&out);
    // The portable verifier uses only Rust modules.
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }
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
        format!("{app}/csrc/plane_lift.hpp"),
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
            // Keep the original terminal for previously issued integer packets.
            let prefix = if i == 0 {
                "legacy"
            } else {
                c.arg("-DSPARK_PLANE_LIFT");
                "plane"
            };
            for name in ["bind", "open", "plane_lift"] {
                c.arg(format!("-Dspark_{name}={prefix}_{name}"));
            }
            c.args(["-std=c++20", "-I", headers, "-Wall", "-Wextra"]);
            c.args(["-Wno-unused-parameter", "-include", "unordered_map"]);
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

/// Keep changes to the shared circuit local to this application. Apply a
/// checked unified diff only to fresh copies in Cargo's private build tree.
fn adapt_protocol(out: &std::path::Path) {
    let source = std::path::Path::new("../sparkprove-zkml/src");
    println!("cargo:rustc-check-cfg=cfg(feature, values(\"external_routed\"))");
    let modules = ["ntt", "outer", "protocol", "transcript"];
    let mut declarations = String::new();
    for name in modules {
        declarations.push_str(&format!("mod {name};\n"));
    }
    std::fs::write(out.join("masks.rs"), "mod gaussian;\n").unwrap();
    std::fs::write(out.join("modules.rs"), declarations).unwrap();
    for name in modules.into_iter().chain(["gaussian", "cdt"]) {
        let src = source.join(format!("{name}.rs"));
        println!("cargo:rerun-if-changed={}", src.display());
        std::fs::copy(&src, out.join(src.file_name().unwrap())).unwrap();
    }
    println!("cargo:rerun-if-changed=src/protocol.patch");
    let mut patch = Command::new("patch");
    patch
        .current_dir(out)
        .args(["-p1", "-f", "-F0", "-i"])
        .arg(std::fs::canonicalize("src/protocol.patch").unwrap());
    run(patch);
}
