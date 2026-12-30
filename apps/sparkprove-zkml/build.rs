use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/metal_zkml.m");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("metal_zkml.o");
    let lib_path = out_dir.join("libmetal_zkml.a");

    let status = Command::new("clang")
        .args([
            "-O3",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-c",
            "csrc/metal_zkml.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke clang for csrc/metal_zkml.m");
    assert!(status.success(), "clang failed compiling csrc/metal_zkml.m");

    println!("cargo:rerun-if-changed=csrc/plane_lift.hpp");
    let headers = "../../prover/libspliff/include";
    let b3 = "../../third_party/blake3";
    println!("cargo:rerun-if-changed=csrc/cap.cpp");
    for h in [
        "common.hpp",
        "cone.hpp",
        "stage1.hpp",
        "zk_gaussian.hpp",
        "outer_pcs.hpp",
    ] {
        println!("cargo:rerun-if-changed={headers}/spliff/{h}");
    }
    println!("cargo:rerun-if-changed=../../prover/wire_domains.h");
    println!("cargo:rerun-if-changed={b3}");
    let mut objects = vec![obj_path];
    for source in [
        "cap.cpp",
        "blake3.c",
        "blake3_dispatch.c",
        "blake3_portable.c",
        "blake3_neon.c",
    ] {
        let obj = out_dir.join(format!("{source}.o"));
        let mut build = if source.ends_with(".cpp") {
            let mut c = Command::new("clang++");
            c.args([
                "-std=c++20",
                "-I",
                headers,
                "-DSPARK_PLANE_LIFT",
                "csrc/cap.cpp",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
            ]);
            c
        } else {
            let mut c = Command::new("clang");
            c.arg(format!("{b3}/{source}"));
            c
        };
        // Keep the C backend isolated from the Rust blake3 crate.
        for name in [
            "compress_in_place_portable",
            "compress_xof_portable",
            "hash_many_portable",
            "hash_many_neon",
        ] {
            build.arg(format!("-Dblake3_{name}=spark_blake3_{name}"));
        }
        assert!(build
            .args(["-O3", "-mcpu=native", "-c", "-o"])
            .arg(&obj)
            .status()
            .unwrap()
            .success());
        objects.push(obj);
    }
    println!("cargo:rustc-link-lib=c++");
    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .args(objects)
        .status()
        .expect("Failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libmetal_zkml.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=metal_zkml");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
}
