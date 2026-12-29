//! Single-threaded verifier. Each instance owns a pinned model and its public
//! tables. Host buffers are separate allocations, checked on every ABI call.
#![cfg(target_arch = "wasm32")]
#![allow(dead_code)]

#[path = "wasm/cap.rs"]
mod cap;
mod contract;
mod field;
mod freivalds_zk;
#[path = "../../sglang-tpu-prove/src/kernels_portable.rs"]
mod kernels;
mod metal;
mod moe_transformer;
mod ntt;
mod outer;
mod positive_cone;
mod protocol;
#[path = "wasm/simd.rs"]
mod simd;
#[path = "wasm/stream.rs"]
mod stream;
mod sumcheck;
mod terminal;
mod transcript;

use moe_transformer::{run, Model, Shape};
use ntt::{Key, RootKey, BLIND, C, D};
use positive_cone::{Cone, Mode};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};
use transcript::{Check, Tape};

type Matrix = Arc<Vec<u64>>;
thread_local! {
    static MATRICES: RefCell<BTreeMap<[u8;32], Matrix>> = RefCell::default();
    static HOST: RefCell<Host> = RefCell::default();
}
fn cached_matrix(seed: [u8; 32], len: usize, expand: fn(&[u8; 32], usize) -> Vec<u64>) -> Matrix {
    MATRICES.with_borrow_mut(|m| {
        m.entry(seed)
            .or_insert_with(|| Arc::new(expand(&seed, len)))
            .clone()
    })
}

struct Verifier {
    pinned: Vec<u8>,
    model: Model,
    root: outer::Root,
    graphs: BTreeMap<usize, Cone>,
}
impl Verifier {
    fn new(pinned: &[u8]) -> Check<Self> {
        // Bound allocation before constructing even the public graph.
        if ![Shape::MATCH, Shape::SMALL]
            .iter()
            .any(|sh| pinned.starts_with(&sh.bytes()))
        {
            return Err("unsupported shape");
        }
        let (model, root) = protocol::public_model(pinned)?;
        let mut v = Self {
            pinned: pinned.to_vec(),
            model,
            root,
            graphs: BTreeMap::new(),
        };
        // The third fold can have up to 400,000 digits. A fourth
        // fold adds two deferred roots. Each shorter layout uses a
        // prefix of every slot table because the stream ID and rank
        // are independent of its length.
        for count in [7, 9] {
            cap::prepare(count, 400_000)?;
        }
        // Warm the common attention lengths. Keep one more template
        // for other lengths, including when supplied by the host.
        for n in [8, 64] {
            v.prepare(n)?;
        }
        Ok(v)
    }
    fn prepare(&mut self, n: usize) -> Check<()> {
        if self.graphs.contains_key(&n) {
            return Ok(());
        }
        if !(1..=128).contains(&n) {
            return Err("sequence length");
        }
        let m = &self.model;
        let (_, c) = run(m, &vec![0; n], 1, Mode::Verify, Some(&[0]));
        let h = m.h;
        let k = (m.k + (c.bits * c.lanes()).div_ceil(h)).next_multiple_of(64);
        let size = h
            .checked_mul(k)
            .filter(|&x| x < 1 << 31)
            .ok_or("bit column size")?;
        let masks = |x| 36 + 24 * field::log(x);
        let aux = 2 * (4096 + k * 256)
            + masks(size + 2)
            + masks(freivalds_zk::count(&c, m) + size / 64 + 2);
        let linear = |off, size| off + 24 * field::log(size) + 12;
        let root = |label: &str, len: usize| {
            let n = len.next_multiple_of(4 * D) + BLIND;
            RootKey::verifier(label, n);
            n
        };
        Key::verifier("bit columns", h + BLIND);
        let mut len = root("weights", 4 * C * m.k)
            + root("activations", 4 * C * (k - m.k))
            + root("Gram Bin1 Libra", linear(aux, size))
            + root("column evaluations", k * D * 12)
            + 2 * (h + BLIND);
        for hop in 2..=4 {
            if hop == 4 && len <= 400_000 {
                break;
            }
            let (key, label, h, k) = outer::hop_shape(len, hop);
            Key::verifier(key, h + BLIND);
            len = root(label, linear(4 * C * k, k * h))
                + root("column evaluations", k * D * 12)
                + 2 * (h + BLIND);
        }
        if len > 400_000 {
            return Err("unsupported final length");
        }
        self.graphs.retain(|&t, _| matches!(t, 8 | 64));
        self.graphs.insert(n, c);
        Ok(())
    }
    fn verify(&mut self, q: &[u8], proof: &[u8]) -> Check<()> {
        let (mut tokens, answers) = protocol::parse_request(self.model.sh, q)?;
        tokens.extend_from_slice(&answers[..answers.len() - 1]);
        self.prepare(tokens.len())?;
        let c = self.graphs.get_mut(&tokens.len()).unwrap();
        c.tokens = tokens;
        c.answers = answers;
        let mut tr = Tape::new(Some(proof.to_vec()), &self.pinned, q);
        protocol::combined(&mut tr, &self.model, c, &[], &[], self.root.clone())
    }
}

#[derive(Default)]
struct Host {
    buffers: BTreeMap<usize, Vec<u8>>,
    generation: u32,
    verifier: Option<Verifier>,
}
impl Host {
    fn clear(&mut self) {
        self.verifier = None;
        MATRICES.with_borrow_mut(|m| m.clear());
        cap::clear();
    }
}
#[no_mangle]
pub extern "C" fn wasm_alloc(n: usize) -> usize {
    if n == 0 || n > 4 << 20 {
        return 0;
    }
    HOST.with_borrow_mut(|h| {
        let mut b = vec![0; n];
        let ptr = b.as_mut_ptr() as usize;
        h.buffers.insert(ptr, b);
        ptr
    })
}
#[no_mangle]
pub extern "C" fn wasm_free(ptr: usize) {
    HOST.with_borrow_mut(|h| {
        h.buffers.remove(&ptr);
    });
}
#[no_mangle]
pub extern "C" fn wasm_prepare_verifier(ptr: usize, len: usize) -> u32 {
    HOST.with_borrow_mut(|h| {
        h.clear();
        let Some(bytes) = h.buffers.get(&ptr).and_then(|b| b.get(..len)) else {
            return 0;
        };
        let Ok(v) = Verifier::new(bytes) else {
            return 0;
        };
        h.generation = h.generation.wrapping_add(1).max(1);
        h.verifier = Some(v);
        h.generation
    })
}
#[no_mangle]
pub extern "C" fn wasm_prepare_length(handle: u32, n: usize) -> i32 {
    HOST.with_borrow_mut(|h| {
        if handle != h.generation {
            return 1;
        }
        i32::from(h.verifier.as_mut().is_none_or(|v| v.prepare(n).is_err()))
    })
}
#[no_mangle]
pub extern "C" fn wasm_drop_verifier(handle: u32) {
    HOST.with_borrow_mut(|h| {
        if h.generation == handle {
            h.clear()
        }
    })
}
#[no_mangle]
pub extern "C" fn wasm_verify_packet(
    handle: u32,
    req: usize,
    rlen: usize,
    proof: usize,
    plen: usize,
) -> i32 {
    HOST.with_borrow_mut(|h| {
        if handle != h.generation || rlen > 1024 || plen > 4 << 20 {
            return 1;
        }
        let Some(v) = h.verifier.as_mut() else {
            return 1;
        };
        let Some(q) = h.buffers.get(&req).and_then(|b| b.get(..rlen)) else {
            return 1;
        };
        let Some(p) = h.buffers.get(&proof).and_then(|b| b.get(..plen)) else {
            return 1;
        };
        if let Err(e) = v.verify(q, p) {
            profile(e);
            return 1;
        }
        0
    })
}
fn profile(stage: &str) {
    #[cfg(feature = "profile")]
    {
        #[link(wasm_import_module = "env")]
        extern "C" {
            fn mark(s: *const u8, n: usize);
        }
        unsafe { mark(stage.as_ptr(), stage.len()) }
    }
    let _ = stage;
}
