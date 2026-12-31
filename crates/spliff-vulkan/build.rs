use std::{env, fs, io, path::PathBuf, process::Command};

const KERNELS: &[&str] = &[
    "trace_bitslice",
    "trace_window",
    "trace_sha256",
    "trace_blake3",
    "gram_bin1",
    "b4_ntt_panel",
    "b4_gemm_16col",
    "fold_int8",
    "panel_digest",
    "tensor",
    "gather",
    "pm60",
    "spectrum",
    "tree_dot",
    "trace_keccak",
    "quotient_ntt",
    "quotient_dot",
    "radix_init",
    "radix_bind",
    "radix_grid",
    "digit_encode",
    "digit_dot",
    "digit_partial",
    "digit_fold",
    "digit_init",
    "digit_hist",
    "digit_bins",
    "digit_grid",
    "digit_bind",
    "qwen4",
    "w0_unpack",
    "w0_gram",
    "w0_grid",
    "w0_bind",
    "w0_matrix",
    "w0_z",
    "w0_projection",
    "w0_contract",
    "b4_adjoint",
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    for var in [
        "GLSLC",
        "GLSLANG_VALIDATOR",
        "PATH",
        "SPLIFF_DISABLE_VULKAN",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    // One invocation accumulates a pair of rows for each frequency.
    assert_eq!(spliff_core::B4_RANK % 2, 0);
    let mut kernels = String::new();
    let mut compile_error: Option<String> = None;
    let disabled = env::var_os("SPLIFF_DISABLE_VULKAN").is_some();
    if !disabled {
        'compiler: for (var, program, flags) in [
            (
                "GLSLC",
                "glslc",
                &["--target-env=vulkan1.3", "--target-spv=spv1.6", "-O"][..],
            ),
            (
                "GLSLANG_VALIDATOR",
                "glslangValidator",
                &["--target-env", "vulkan1.3", "-V"][..],
            ),
        ] {
            let exe = env::var_os(var).unwrap_or_else(|| program.into());
            let mut compiled = String::new();
            for kernel in KERNELS {
                let spv = out.join(format!("{kernel}.spv"));
                let result = Command::new(&exe)
                    .args(flags)
                    .arg(format!("-DB4_RANK={}u", spliff_core::B4_RANK))
                    .arg(format!("-DB4_IMAGE={}u", spliff_core::b4::IMAGE))
                    .arg(format!("shaders/{kernel}.comp"))
                    .arg("-o")
                    .arg(&spv)
                    .output();
                match result {
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue 'compiler,
                    Err(e) => panic!("cannot run {exe:?}: {e}"),
                    Ok(r) if !r.status.success() => {
                        let mut diag = String::new();
                        for line in r
                            .stdout
                            .split(|&b| b == b'\n')
                            .chain(r.stderr.split(|&b| b == b'\n'))
                        {
                            if !line.is_empty() {
                                let text = String::from_utf8_lossy(line);
                                println!("cargo:warning={program}: {text}");
                                diag.push_str(&text);
                                diag.push('\n');
                            }
                        }
                        compile_error = Some(format!(
                            "{program} failed on shaders/{kernel}.comp:\n{diag}"
                        ));
                        continue 'compiler;
                    }
                    Ok(_) => {}
                }
                let bytes = fs::read(&spv).unwrap();
                assert_eq!(
                    bytes.get(..8),
                    Some(&[3, 2, 35, 7, 0, 6, 1, 0][..]),
                    "expected SPIR-V 1.6"
                );
                compiled.push_str(&format!("include_bytes!(\"{kernel}.spv\"),"));
            }
            kernels = compiled;
            break;
        }
    }
    if kernels.is_empty() && !disabled {
        if let Some(err) = compile_error {
            panic!("Vulkan shader compilation failed:\n{err}");
        }
        println!("cargo:warning=Vulkan disabled. Install glslc or glslangValidator with SPIR-V 1.6 support and rebuild.");
    }
    let mut registry = format!("const SHADERS: &[&[u8]] = &[{kernels}];\n");
    registry.push_str(&format!("const KERNEL_NAMES: &[&str] = &{KERNELS:?};\n"));
    for (id, name) in KERNELS.iter().enumerate() {
        registry.push_str(&format!(
            "pub const {}: usize = {id};\n",
            name.to_uppercase()
        ));
    }
    fs::write(out.join("shaders.rs"), registry).unwrap();
}
