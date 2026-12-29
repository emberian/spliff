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

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating libmetal_zkml.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=metal_zkml");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
}
