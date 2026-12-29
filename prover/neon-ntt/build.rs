// Direct rustc users already link the same C objects in the application.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let dir = PathBuf::from("../../third_party/blake3");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    let mut ar = Command::new(env::var_os("AR").unwrap_or_else(|| "ar".into()));
    ar.arg("crs").arg(out.join("libblake3.a"));
    for src in [
        "blake3",
        "blake3_dispatch",
        "blake3_neon",
        "blake3_portable",
    ] {
        let obj = out.join(format!("{src}.o"));
        let status = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-O3", "-fPIC", "-DBLAKE3_USE_NEON=1", "-c"])
            .arg(dir.join(format!("{src}.c")))
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap();
        assert!(status.success());
        ar.arg(obj);
    }
    assert!(ar.status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=blake3");
}
