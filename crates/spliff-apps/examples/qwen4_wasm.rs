//! Zero-import verifier for linked integer MoE receipts whose active
//! matrices fit in linear memory. Upload the untrusted public openings
//! before calling verify. The verifier authenticates each matrix in use.
fn main() {}

#[cfg(target_family = "wasm")]
mod reader {
    use spliff_apps::{
        co_inference::qwen4::{self, Matrices},
        Result,
    };
    use spliff_core::TerminalProfile;
    use std::{cell::RefCell, collections::BTreeMap};

    thread_local! {
        static DATA:RefCell<Vec<u8>>=const { RefCell::new(Vec::new()) };
        static MATRICES:RefCell<BTreeMap<(usize,usize),Vec<i8>>>=const { RefCell::new(BTreeMap::new()) };
    }
    struct Key;
    impl Matrices for Key {
        fn load(&self, layer: usize, expert: usize) -> Result<Vec<i8>> {
            MATRICES.with_borrow(|m| {
                m.get(&(layer, expert))
                    .cloned()
                    .ok_or_else(|| "missing matrix".into())
            })
        }
    }

    #[no_mangle]
    pub extern "C" fn init_key(layer: usize, expert: usize) -> *mut i8 {
        if layer >= 40 || expert > qwen4::ROUTER {
            return std::ptr::null_mut();
        }
        let bytes = if expert == qwen4::ROUTER {
            2048 * 256
        } else {
            3 * 2048 * 512
        };
        MATRICES.with_borrow_mut(|m| {
            m.entry((layer, expert))
                .or_insert_with(|| vec![0; bytes])
                .as_mut_ptr()
        })
    }

    #[no_mangle]
    pub extern "C" fn input(n: usize) -> *mut u8 {
        DATA.with_borrow_mut(|v| {
            v.resize(n, 0);
            v.as_mut_ptr()
        })
    }

    #[no_mangle]
    pub extern "C" fn verify(n: usize, audit: bool) -> bool {
        DATA.with_borrow(|v| {
            v.split_at_checked(n).is_some_and(|(s, p)| {
                let profile = TerminalProfile::CompactZk;
                if audit {
                    qwen4::audit(&Key, s, p, profile).is_ok()
                } else {
                    qwen4::verify(&Key, s, p, profile)
                }
            })
        })
    }
}
