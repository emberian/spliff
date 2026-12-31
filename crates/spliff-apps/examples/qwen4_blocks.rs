//! Native block prover and wasm32 standalone reader. The host may supply
//! arbitrary matrices. The reader checks each opening against the pinned key.
#[cfg(target_arch = "wasm32")]
mod reader {
    use spliff_apps::{
        co_inference::qwen4::{self, Matrices},
        Result,
    };
    use spliff_core::TerminalProfile;
    use std::cell::RefCell;

    thread_local! { static DATA:RefCell<Vec<u8>> = const {RefCell::new(Vec::new())}; }
    #[link(wasm_import_module = "qwen")]
    extern "C" {
        fn matrix(layer: usize, expert: usize, ptr: *mut i8, len: usize) -> usize;
    }
    struct Source;
    impl Matrices for Source {
        fn load(&self, layer: usize, expert: usize) -> Result<Vec<i8>> {
            use spliff_apps::co_inference::dense::{EXPERTS, HIDDEN, INTER};
            let mut data = vec![
                0;
                if expert == qwen4::ROUTER {
                    HIDDEN * EXPERTS
                } else {
                    3 * HIDDEN * INTER
                }
            ];
            // The host copies one public matrix into this live buffer.
            if unsafe { matrix(layer, expert, data.as_mut_ptr(), data.len()) } != data.len() {
                return Err("missing public matrix".into());
            }
            Ok(data)
        }
    }
    #[no_mangle]
    pub extern "C" fn input(n: usize) -> *mut u8 {
        DATA.with_borrow_mut(|d| {
            d.resize(n, 0);
            d.as_mut_ptr()
        })
    }

    #[no_mangle]
    pub extern "C" fn verify(n: usize, profile: u32, audit: bool) -> bool {
        let p = match profile {
            0 => TerminalProfile::CompactZk,
            1 => TerminalProfile::ZeroAbortZk,
            2 => TerminalProfile::StatisticalLhlZk,
            _ => return false,
        };
        DATA.with_borrow(|d| {
            d.split_at_checked(n).is_some_and(|(s, b)| {
                if audit {
                    qwen4::audit(&Source, s, b, p).is_ok()
                } else {
                    qwen4::verify(&Source, s, b, p)
                }
            })
        })
    }
}
#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> spliff_apps::Result<()> {
    use spliff_apps::{
        co_inference::qwen4::{self, Matrices},
        unsloth_gguf::IntegerBank,
        Result,
    };
    use spliff_core::TerminalProfile;
    use std::{fs, io::Write, path::Path};
    struct Export<'a>(&'a IntegerBank, &'a Path);
    impl Matrices for Export<'_> {
        fn load(&self, l: usize, e: usize) -> Result<Vec<i8>> {
            let w = self.0.load(l, e)?;
            let path = self.1.join(format!("{l}-{e}"));
            if !path.exists() {
                let mut file = fs::File::create_new(path)?;
                for chunk in w.as_chunks::<16384>().0 {
                    file.write_all(&chunk.map(|x| x as u8))?;
                }
            }
            Ok(w)
        }
    }
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    let [root, input, out] = a.as_slice() else {
        return Err("expected GGUF_DIR INPUT_Q8 NEW_DIR".into());
    };
    let bank = IntegerBank::open(Path::new(root))?;
    let dir = Path::new(out);
    fs::create_dir(dir)?;
    let session = qwen4::Session::read(&bank, fs::File::open(input)?)?;
    let receipt = session.seal(&Export(&bank, dir), TerminalProfile::CompactZk)?;
    fs::write(dir.join("statement"), receipt.statement)?;
    fs::write(dir.join("proof"), receipt.receipt_bytes)?;
    Ok(())
}
