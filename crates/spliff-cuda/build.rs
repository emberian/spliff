use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[path = "src/limits.rs"]
mod limits;

fn main() {
    println!("cargo:rerun-if-changed=src/limits.rs");
    println!("cargo:rerun-if-changed=kernels/ampere.cu");
    println!("cargo:rerun-if-changed=kernels/compact.cuh");
    println!("cargo:rerun-if-changed=kernels/quotient.cuh");
    println!("cargo:rerun-if-changed=kernels/range.cuh");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=PATH");
    println!("cargo:rerun-if-env-changed=SPLIFF_CUDA_PTX");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ampere.ptx");
    let ptx = if let Some(path) = env::var_os("SPLIFF_CUDA_PTX") {
        println!("cargo:rerun-if-changed={}", path.to_string_lossy());
        fs::read(path).expect("read SPLIFF_CUDA_PTX")
    } else {
        let compiler = env::var_os("NVCC");
        match Command::new(compiler.as_deref().unwrap_or("nvcc".as_ref()))
            .arg(format!("-DB4_RANK={}", spliff_core::B4_RANK))
            .arg(format!("-DSPLIFF_MAX_WIDTH={}", limits::MAX_WIDTH))
            .arg(format!("-DSPLIFF_KEY_BITS={}", limits::KEY_BITS))
            .args(["--ptx", "-O3", "-arch=sm_86", "kernels/ampere.cu", "-o"])
            .arg(&output)
            .status()
        {
            Ok(status) if status.success() => fs::read(&output).unwrap(),
            Err(e) if compiler.is_none() && e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            other => panic!("failed to compile device PTX: {other:?}"),
        }
    };
    // cuModuleLoadDataEx takes a NUL-terminated buffer, including for textual PTX.
    let mut data = ptx;
    if data.last() != Some(&0) {
        data.push(0);
    }
    fs::write(output, data).unwrap();
}
