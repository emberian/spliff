fn main() {
    compile_registry();
    for file in [
        "keygen.cpp",
        "common.h",
        "field.h",
        "statement.hpp",
        "rice.hpp",
        "reader.cpp",
        "key.S",
    ] {
        println!("cargo:rerun-if-changed={file}");
    }
    let out = std::path::PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut b3 = cc::Build::new();
    b3.files(["blake3.c", "blake3_portable.c", "blake3_dispatch.c"]);
    for name in ["sse2", "sse41", "avx2", "avx512"] {
        b3.file(format!("blake3_{name}_x86-64_unix.S"));
    }
    b3.compile("slot_b3");
    let mut cpp = cc::Build::new();
    cpp.cpp(true)
        .include(".")
        .std("c++20")
        .flag("-march=native")
        .flag("-fno-strict-aliasing")
        .flag("-Wno-deprecated-enum-enum-conversion");
    let generator = out.join("keygen");
    assert!(cpp
        .get_compiler()
        .to_command()
        .arg("keygen.cpp")
        .arg(out.join("libslot_b3.a"))
        .arg("-o")
        .arg(&generator)
        .status()
        .unwrap()
        .success());
    assert!(std::process::Command::new(generator)
        .current_dir(&out)
        .status()
        .unwrap()
        .success());
    cpp.file("reader.cpp").compile("slot_reader");
    cc::Build::new()
        .include(&out)
        .file("key.S")
        .compile("slot_key");
}
