//! Generate and verify the same masked Qwen4 packet on native and Wasm.
#[cfg(not(target_family = "wasm"))]
fn main() -> spliff_apps::Result<()> {
    use spliff_apps::qwen4_full::{prove, FullQwen4IntModel};
    use spliff_core::TerminalProfile;
    use std::{fs, path::Path};
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    let [root, mode, out, rest @ ..] = a.as_slice() else {
        return Err(
            "MODEL_DIR prove|verify|inspect OUTPUT_DIR [comma-separated prompt] [winner]".into(),
        );
    };
    let model = FullQwen4IntModel::open(Path::new(root))?.with_dense_cache(false);
    let dir = Path::new(out);
    let profile = TerminalProfile::CompactZk;
    if mode == "verify" {
        let mut stmt = fs::read(dir.join("statement"))?;
        let mut bytes = fs::read(dir.join("proof"))?;
        let start = std::time::Instant::now();
        if !prove::verify(&model, &stmt, &bytes, profile) {
            return Err("verification failed".into());
        }
        println!(
            "verified {:?}, {} statement bytes, {} proof bytes, {:?}",
            prove::tokens(model.root(), &stmt),
            stmt.len(),
            bytes.len(),
            start.elapsed()
        );
        if rest.iter().any(|s| s == "--tamper") {
            for i in [0, 36, stmt.len() - 4] {
                stmt[i] ^= 1;
                assert!(!prove::verify(&model, &stmt, &bytes, profile));
                stmt[i] ^= 1;
            }
            // The first boundary image has 26*64 canonical PM60 coefficients.
            for i in [0, 26 * 64 * 8, bytes.len() - 1] {
                bytes[i] ^= 1;
                assert!(!prove::verify(&model, &stmt, &bytes, profile));
                bytes[i] ^= 1;
            }
            for j in 0..25 {
                let i = (2 * j + 1) * bytes.len() / 50;
                bytes[i] ^= 1 << (j % 8);
                assert!(!prove::verify(&model, &stmt, &bytes, profile));
                bytes[i] ^= 1 << (j % 8);
            }
            assert!(!prove::verify(
                &model,
                &stmt,
                &bytes[..bytes.len() - 1],
                profile
            ));
            bytes.push(0);
            assert!(!prove::verify(&model, &stmt, &bytes, profile));
            println!("rejected root, prompt, generated token, boundary, router, final response, framing and 25/25 bit changes");
        }
        return Ok(());
    }
    let prompt = rest
        .first()
        .map_or("9419,1814", String::as_str)
        .split(',')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    let next = match rest.get(1) {
        Some(s) => s.parse::<u32>()?,
        None => model.predict(&prompt)?,
    };
    eprintln!("{prompt:?} -> {next}");
    if mode == "inspect" {
        return prove::check_witness(&model, &prompt, &[next]);
    }
    if mode != "prove" {
        return Err("unknown command".into());
    }
    let stmt = prove::statement(model.root(), &prompt, &[next])?;
    fs::create_dir(dir)?;
    fs::write(dir.join("statement"), &stmt)?;
    let bytes = prove::prove(&model, &prompt, &[next], profile, None)?;
    fs::write(dir.join("proof"), &bytes)?;
    println!(
        "{} statement bytes, {} proof bytes",
        stmt.len(),
        bytes.len()
    );
    Ok(())
}

#[cfg(target_family = "wasm")]
fn main() {}

#[cfg(target_family = "wasm")]
mod reader {
    use spliff_apps::qwen4_full::{prove, FullQwen4Catalog};
    use spliff_core::TerminalProfile;
    use std::cell::RefCell;

    thread_local! {static DATA:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};}
    #[link(wasm_import_module = "qwen")]
    extern "C" {
        fn page(shard: u32, offset: u64, ptr: *mut u8, len: u32) -> u32;
    }
    #[no_mangle]
    pub extern "C" fn input(n: u32) -> *mut u8 {
        DATA.with_borrow_mut(|v| {
            v.resize(n as usize, 0);
            v.as_mut_ptr()
        })
    }
    #[no_mangle]
    pub extern "C" fn verify(n: u32) -> bool {
        let Ok(catalog) = FullQwen4Catalog::pinned() else {
            return false;
        };
        DATA.with_borrow(|v| {
            v.split_at_checked(n as usize).is_some_and(|(stmt, receipt)| {
                prove::verify_pages(
                    &catalog,
                    &|name, i| {
                        let t = catalog.tensor(name)?;
                        let (offset, len) = t.page_range(i)?;
                        let mut bytes = vec![0; len];
                        // The host writes exactly one live, pre-sized buffer. The
                        // embedded catalog checks the page before it is decoded.
                        let shard = u32::try_from(t.shard)?;
                        let len = u32::try_from(len)?;
                        if unsafe { page(shard, offset, bytes.as_mut_ptr(), len) } != len {
                            return Err("short GGUF page".into());
                        }
                        Ok(bytes)
                    },
                    stmt,
                    receipt,
                    TerminalProfile::CompactZk,
                )
            })
        })
    }
}
