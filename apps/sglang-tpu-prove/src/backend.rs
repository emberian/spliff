//! The accelerator ABI declared by `metal.rs` of the sparkprove app, without
//! Metal. Every kernel has an exact host implementation here. The
//! bit and digit commitments, Gram matrix, Bin1 projection and bit fold
//! can instead be sent to a kernel service that evaluates them as
//! INT8 matrix products; see `sgl_jax_prove/kernel_service.py`.
//!
//! The service is untrusted by construction: its outputs enter the proof as
//! commitments and committed statistics, and the standalone verifier rejects a
//! proof built from a wrong one.
use crate::{
    field::*,
    ntt::{ntt, twiddles, C, D, RANK},
    positive_cone::Cell,
    sumcheck::Pair,
};
use rayon::prelude::*;
use std::{
    ffi::{c_char, c_void},
    io::{Read, Write},
    os::unix::net::UnixStream,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Mutex, OnceLock,
    },
    time::Instant,
};

/// Signed base-256 limbs of one coefficient of the commitment key.
pub const LIMBS: usize = 8;

const NAMES: [&str; 9] = [
    "commit",
    "gram",
    "bin1",
    "bit_planes",
    "weight_planes",
    "round",
    "fold_bits",
    "key_upload",
    "outer",
];
static CALLS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static NANOS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static REMOTE_CALLS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static RINGS: AtomicU64 = AtomicU64::new(0);
static RINGS_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn timed<T>(op: usize, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let v = f();
    CALLS[op].fetch_add(1, Relaxed);
    NANOS[op].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    v
}

/// One JSON object per process: wall time and call counts per kernel, and how
/// many commitment rings were skipped as zero.
pub fn report() -> String {
    let mut s = String::from("{");
    for (i, name) in NAMES.iter().enumerate() {
        s += &format!(
            "\"{name}\":{{\"calls\":{},\"remote_calls\":{},\"ms\":{:.3}}},",
            CALLS[i].load(Relaxed),
            REMOTE_CALLS[i].load(Relaxed),
            NANOS[i].load(Relaxed) as f64 / 1e6
        );
    }
    s += &format!(
        "\"commit_rings\":{},\"commit_rings_skipped\":{},\"service\":{}}}",
        RINGS.load(Relaxed),
        RINGS_SKIPPED.load(Relaxed),
        remote().is_some()
    );
    s
}

// ---------------------------------------------------------------------------
// Kernel service client

const OP_INFO: u32 = 0;
const OP_PUT_KEY: u32 = 1;
const OP_COMMIT: u32 = 2;
const OP_GRAM: u32 = 3;
const OP_BIN1: u32 = 4;
const OP_OUTER: u32 = 5;
const OP_FOLD: u32 = 6;
const OP_PACKED_KEY: u32 = 7;
const OP_PACKED: u32 = 8;
const OP_BITNESS_INIT: u32 = 9;
const OP_BITNESS_BATCH: u32 = 10;
const OP_COLUMN_INIT: u32 = 11;
const OP_COLUMN_BATCH: u32 = 12;
const OP_COLUMN_END: u32 = 13;
const OP_DIGIT_KEY: u32 = 14;
const OP_DIGIT: u32 = 15;

struct Remote {
    stream: UnixStream,
    // (address, length, three sampled words) of each uploaded key.
    keys: Vec<(usize, usize, [u64; 3])>,
    commit: bool,
    packed: bool,
    packed_key: Option<(usize, usize)>,
    digit_key: Option<(usize, usize)>,
    gram: bool,
    bin1: bool,
    outer: bool,
    fold: bool,
    check: bool,
}

fn bytes<T>(x: &[T]) -> &[u8] {
    // Only used with plain integer slices.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

impl Remote {
    fn call(&mut self, op: u32, args: &[u64], bufs: &[&[u8]]) -> Vec<Vec<u8>> {
        let mut head = b"SPKQ".to_vec();
        head.extend(op.to_le_bytes());
        head.extend((args.len() as u32).to_le_bytes());
        for a in args {
            head.extend(a.to_le_bytes());
        }
        head.extend((bufs.len() as u32).to_le_bytes());
        let io = "kernel service connection";
        self.stream.write_all(&head).expect(io);
        for b in bufs {
            self.stream
                .write_all(&(b.len() as u64).to_le_bytes())
                .expect(io);
            self.stream.write_all(b).expect(io);
        }
        self.stream.flush().expect(io);
        let mut word = [0u8; 12];
        self.stream.read_exact(&mut word).expect(io);
        assert_eq!(&word[..4], b"SPKR", "kernel service reply");
        let status = u32::from_le_bytes(word[4..8].try_into().unwrap());
        let count = u32::from_le_bytes(word[8..12].try_into().unwrap());
        let mut out = vec![];
        for _ in 0..count {
            let mut len = [0u8; 8];
            self.stream.read_exact(&mut len).expect(io);
            let mut v = vec![0; u64::from_le_bytes(len) as usize];
            self.stream.read_exact(&mut v).expect(io);
            out.push(v);
        }
        if status != 0 {
            let msg = out.first().map(|v| String::from_utf8_lossy(v).into_owned());
            panic!("kernel service failed op {op}: {}", msg.unwrap_or_default());
        }
        out
    }
    fn key_id(&mut self, key: &[u64]) -> u64 {
        let print = [key[0], key[key.len() / 2], key[key.len() - 1]];
        let entry = (key.as_ptr() as usize, key.len(), print);
        if let Some(i) = self.keys.iter().position(|k| *k == entry) {
            return i as u64;
        }
        let id = self.keys.len() as u64;
        let limbs = timed(7, || key_limbs(key));
        REMOTE_CALLS[7].fetch_add(1, Relaxed);
        let rings = (key.len() / C) as u64;
        self.call(
            OP_PUT_KEY,
            &[id, rings, RANK as u64, LIMBS as u64, D as u64],
            &[bytes(&limbs)],
        );
        self.keys.push(entry);
        id
    }
}

fn remote() -> Option<&'static Mutex<Remote>> {
    static R: OnceLock<Option<Mutex<Remote>>> = OnceLock::new();
    R.get_or_init(|| {
        let path = std::env::var_os("SPLIFF_KERNEL_SERVICE")?;
        let stream = UnixStream::connect(&path)
            .unwrap_or_else(|e| panic!("kernel service at {path:?}: {e}"));
        let ops = std::env::var("SPLIFF_KERNEL_OPS")
            .unwrap_or_else(|_| "commit,gram,bin1,outer,fold".into());
        let has = |name: &str| ops.split(',').any(|o| o == name);
        let mut r = Remote {
            stream,
            keys: vec![],
            commit: has("commit"),
            packed: has("packed"),
            packed_key: None,
            digit_key: None,
            gram: has("gram"),
            bin1: has("bin1"),
            outer: has("outer"),
            fold: has("fold"),
            check: std::env::var_os("SPLIFF_KERNEL_CHECK").is_some(),
        };
        let info = r.call(OP_INFO, &[], &[]);
        if std::env::var_os("SPLIFF_KERNEL_STATS").is_some() {
            eprintln!("kernel_service={}", String::from_utf8_lossy(&info[0]));
        }
        Some(Mutex::new(r))
    })
    .as_ref()
}

pub fn column_init(height: usize) -> crate::Result<()> {
    let mut service = remote().ok_or("missing fold service")?.lock().unwrap();
    service.call(OP_COLUMN_INIT, &[(height / D) as u64], &[bytes(twiddles())]);
    Ok(())
}

pub fn column_batch(packed: &[u8], coins: &[crate::ntt::Challenge]) -> crate::Result<()> {
    let mut service = remote().ok_or("missing fold service")?.lock().unwrap();
    let freq: Vec<_> = coins.iter().map(|c| c.freq).collect();
    service.call(
        OP_COLUMN_BATCH,
        &[coins.len() as u64],
        &[packed, bytes(&freq)],
    );
    Ok(())
}

pub fn column_end(height: usize, limit: i64) -> crate::Result<Vec<i64>> {
    let mut service = remote().ok_or("missing fold service")?.lock().unwrap();
    let out = service.call(OP_COLUMN_END, &[], &[]);
    if out.len() != 1 || out[0].len() != height * 8 {
        return Err("invalid folded column size".into());
    }
    let mut z = vec![0; height];
    let valid = z
        .par_chunks_exact_mut(D)
        .zip(out[0].par_chunks_exact(D * 8))
        .all(|(a, b)| {
            let raw: [u64; D] = std::array::from_fn(|j| {
                u64::from_le_bytes(b[8 * j..8 * j + 8].try_into().unwrap())
            });
            if raw.iter().any(|&x| x >= P) {
                return false;
            }
            for (dst, x) in a.iter_mut().zip(intt(&raw)) {
                *dst = if x > P / 2 {
                    x as i64 - P as i64
                } else {
                    x as i64
                };
            }
            a.iter().all(|x| x.abs() <= limit)
        });
    if !valid {
        return Err("invalid folded coefficient".into());
    }
    Ok(z)
}

pub fn bitness_enabled() -> bool {
    remote().is_some()
}

pub fn bitness_init(s: usize, lo: &[F], hi: &[F], table: &[Pair]) -> crate::Result<()> {
    let mut service = remote().ok_or("missing bitness service")?.lock().unwrap();
    let out = service.call(
        OP_BITNESS_INIT,
        &[s as u64],
        &[bytes(lo), bytes(hi), bytes(table)],
    );
    if !out.is_empty() {
        return Err("unexpected bitness initialization data".into());
    }
    Ok(())
}

pub fn bitness_batch(offset: usize, packed: &[u8], count: usize) -> crate::Result<Vec<F>> {
    let mut service = remote().ok_or("missing bitness service")?.lock().unwrap();
    let out = service.call(OP_BITNESS_BATCH, &[offset as u64, count as u64], &[packed]);
    if out.len() != 1 || out[0].len() != count * 24 {
        return Err("invalid bitness reply length".into());
    }
    let values: Vec<_> = out[0]
        .chunks_exact(24)
        .map(|b| {
            F(std::array::from_fn(|j| {
                u64::from_le_bytes(b[8 * j..8 * j + 8].try_into().unwrap())
            }))
        })
        .collect();
    if values.iter().any(|x| x.0.iter().any(|&y| y >= P)) {
        return Err("noncanonical bitness reply".into());
    }
    Ok(values)
}

pub fn require_gpu_commit() -> crate::Result<()> {
    let mut r = remote().ok_or("missing kernel service")?.lock().unwrap();
    let info = r.call(OP_INFO, &[], &[]);
    if !r.commit || !r.outer || !std::str::from_utf8(&info[0])?.contains("\"platform\": \"gpu\"") {
        return Err("GPU commitment and outer kernels required".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Ring arithmetic helpers

fn inverse_twiddles() -> &'static [u64; D] {
    static Z: OnceLock<[u64; D]> = OnceLock::new();
    Z.get_or_init(|| twiddles().map(|w| pow(w, P - 2)))
}

/// Inverse of `ntt::ntt` on canonical residues.
pub fn intt(x: &[u64]) -> [u64; D] {
    let mut a: [u64; D] = x.try_into().unwrap();
    let z = inverse_twiddles();
    for k in (0..8).rev() {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let (u, v) = (pair[t], pair[t + d]);
                pair[t] = red(u + v);
                pair[t + d] = mul(red(u + P - v), w);
            }
        }
    }
    let scale = pow(D as u64, P - 2);
    a.map(|v| mul(v, scale))
}

fn forward(x: &[u64; D]) -> [u64; D] {
    // Canonical residues are below 2^61 and so are valid signed inputs.
    let signed: [i64; D] = x.map(|v| v as i64);
    ntt(&signed)
}

/// Coefficient-domain key as signed bytes, laid out [ring][rank][limb][coefficient].
fn key_limbs(key: &[u64]) -> Vec<i8> {
    let mut out = vec![0i8; key.len() * LIMBS];
    out.par_chunks_mut(D * LIMBS)
        .zip(key.par_chunks_exact(D))
        .for_each(|(dst, freq)| {
            for (j, mut c) in intt(freq).into_iter().enumerate() {
                for l in 0..LIMBS {
                    let mut digit = (c & 255) as i64;
                    c >>= 8;
                    if digit >= 128 {
                        digit -= 256;
                        c += 1;
                    }
                    dst[l * D + j] = digit as i8;
                }
                debug_assert_eq!(c, 0);
            }
        });
    out
}

/// Limb sums [rank][limb][coefficient] of one column back to an NTT-domain image.
fn recombine(sums: &[i64], dst: &mut [u64]) {
    for (limbs, out) in sums.chunks_exact(LIMBS * D).zip(dst.chunks_exact_mut(D)) {
        let mut poly = [0u64; D];
        for (j, v) in poly.iter_mut().enumerate() {
            let mut acc = 0i128;
            for l in (0..LIMBS).rev() {
                acc = (acc << 8) + i128::from(limbs[l * D + j]);
            }
            *v = acc.rem_euclid(i128::from(P)) as u64;
        }
        out.copy_from_slice(&forward(&poly));
    }
}

fn ring_live(bits: &[u32], ring: usize, ct: bool, live: &[u8]) -> bool {
    if ct {
        live[ring] != 0
    } else {
        bits[ring * 8..ring * 8 + 8].iter().any(|&x| x != 0)
    }
}

// ---------------------------------------------------------------------------
// Kernels

/// Slot 0 of each column's `tile` partial images receives the whole sum.
fn commit_host(
    bits: &[u32],
    key: &[u64],
    out: &mut [u64],
    rings: usize,
    tile: usize,
    ct: bool,
    live: &[u8],
) {
    out.par_chunks_mut(tile * C)
        .enumerate()
        .for_each(|(col, dst)| {
            dst.fill(0);
            let acc = &mut dst[..C];
            for r in 0..rings {
                let ring = col * rings + r;
                if !ring_live(bits, ring, ct, live) {
                    continue;
                }
                let w = &bits[ring * 8..ring * 8 + 8];
                let s: [i64; D] = std::array::from_fn(|j| i64::from((w[j / 32] >> (j % 32)) & 1));
                let v = ntt(&s);
                let m = &key[r * C..(r + 1) * C];
                for j in 0..C {
                    acc[j] = red(acc[j] + mul(v[j % D], m[j]));
                }
            }
        });
}

fn commit_remote(
    r: &mut Remote,
    bits: &[u32],
    key: &[u64],
    out: &mut [u64],
    rings: usize,
    tile: usize,
    ct: bool,
    live: &[u8],
) {
    let cols = out.len() / (tile * C);
    if r.packed && !ct && matches!(rings, 256 | 65536) {
        // The Qwen4 offline key is held by Key::new for this process's
        // lifetime. Check a full column on the CPU at each key change.
        let identity = (key.as_ptr() as usize, key.len());
        let first = r.packed_key != Some(identity);
        if first {
            timed(7, || {
                r.call(OP_PACKED_KEY, &[rings as u64], &[bytes(key), bytes(twiddles())]);
            });
            REMOTE_CALLS[7].fetch_add(1, Relaxed);
            r.packed_key = Some(identity);
        }
        let reply = r.call(OP_PACKED, &[cols as u64, rings as u64], &[bytes(bits)]);
        assert_eq!(reply[0].len(), cols * C * 8, "packed reply size");
        for (dst, src) in out.chunks_mut(tile * C).zip(reply[0].chunks_exact(C * 8)) {
            dst.fill(0);
            for (v, word) in dst.iter_mut().zip(src.chunks_exact(8)) {
                *v = u64::from_le_bytes(word.try_into().unwrap());
                assert!(*v < P, "noncanonical column");
            }
        }
        if first && !r.check {
            let mut reference = vec![0; C];
            commit_host(&bits[..rings * 8], key, &mut reference, rings, 1, false, &[]);
            assert_eq!(reference, &out[..C], "packed commitment differs from host");
        }
        return;
    }
    let id = r.key_id(key);
    // Only live rings travel: (column, ring) and the eight packed words.
    let pairs: Vec<u32> = (0..cols * rings)
        .into_par_iter()
        .filter(|&i| ring_live(bits, i, ct, live))
        .flat_map_iter(|i| [(i / rings) as u32, (i % rings) as u32])
        .collect();
    let mut packed = Vec::with_capacity(pairs.len() * 4);
    for p in pairs.chunks_exact(2) {
        let ring = p[0] as usize * rings + p[1] as usize;
        packed.extend_from_slice(&bits[ring * 8..ring * 8 + 8]);
    }
    let reply = r.call(
        OP_COMMIT,
        &[id, cols as u64, rings as u64, (pairs.len() / 2) as u64],
        &[bytes(&pairs), bytes(&packed)],
    );
    let sums: Vec<i64> = reply[0]
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(sums.len(), cols * RANK * LIMBS * D, "commit reply size");
    out.par_chunks_mut(tile * C)
        .zip(sums.par_chunks_exact(RANK * LIMBS * D))
        .for_each(|(dst, s)| {
            dst.fill(0);
            recombine(s, &mut dst[..C]);
        });
}

/// 64 super-columns of 256-bit rings. The whole Gram matrix goes to stripe 0.
fn gram_host(bits: &[u32], out: &mut [u32]) {
    let per = bits.len() / 64;
    out.fill(0);
    let pairs: Vec<(usize, usize)> = (0..64).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    let sums: Vec<u32> = pairs
        .par_iter()
        .map(|&(a, b)| {
            let x = &bits[a * per..(a + 1) * per];
            let y = &bits[b * per..(b + 1) * per];
            x.iter().zip(y).map(|(u, v)| (u & v).count_ones()).sum()
        })
        .collect();
    for (&(a, b), s) in pairs.iter().zip(sums) {
        out[64 * a + b] = s;
        out[64 * b + a] = s;
    }
}

fn gram_remote(r: &mut Remote, bits: &[u32], out: &mut [u32]) {
    let reply = r.call(OP_GRAM, &[64, (bits.len() / 64) as u64], &[bytes(bits)]);
    assert_eq!(reply[0].len(), 4096 * 8, "gram reply size");
    out.fill(0);
    for (dst, b) in out.iter_mut().zip(reply[0].chunks_exact(8)) {
        *dst = u32::try_from(u64::from_le_bytes(b.try_into().unwrap())).expect("gram range");
    }
}

/// `out[256 * column + row] = sum_i bit[column][i] * (plus[row][i] - minus[row][i])`.
fn bin1_host(bits: &[u32], key: &[u32], out: &mut [i32], n: usize, ct: bool, live: &[u8]) {
    out.par_chunks_mut(256).enumerate().for_each(|(col, dst)| {
        let column = &bits[col * n..(col + 1) * n];
        let words: Vec<u32> = (0..n as u32)
            .filter(|&w| {
                let i = col * n + w as usize;
                if ct {
                    live[i / 8] & (1 << (i % 8)) != 0
                } else {
                    column[w as usize] != 0
                }
            })
            .collect();
        for (b, s) in dst.iter_mut().enumerate() {
            let row = &key[2 * n * b..2 * n * (b + 1)];
            let mut acc = 0i32;
            for &w in &words {
                let u = column[w as usize];
                let w = w as usize;
                acc +=
                    (u & row[2 * w]).count_ones() as i32 - (u & row[2 * w + 1]).count_ones() as i32;
            }
            *s = acc;
        }
    });
}

fn bin1_remote(r: &mut Remote, bits: &[u32], key: &[u32], out: &mut [i32], n: usize) {
    let k = bits.len() / n;
    let reply = r.call(OP_BIN1, &[k as u64, n as u64], &[bytes(bits), bytes(key)]);
    assert_eq!(reply[0].len(), out.len() * 8, "bin1 reply size");
    for (dst, b) in out.iter_mut().zip(reply[0].chunks_exact(8)) {
        *dst = i32::try_from(i64::from_le_bytes(b.try_into().unwrap())).expect("bin1 range");
    }
}

#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// One word per (bit plane, 32 token positions). Each cell owns its planes.
fn bit_planes(
    cells: &[Cell],
    values: &[i32],
    out: &mut [u32],
    tokens: usize,
    words: usize,
    routed: &[bool],
) {
    let n = cells.len();
    let limit = out.len();
    let dst = Shared(out.as_mut_ptr());
    cells.par_iter().enumerate().for_each(|(i, c)| {
        if !routed.is_empty() && routed[i] {
            return;
        }
        let dst = dst;
        for g in 0..words {
            let mut plane = [0u32; 32];
            for lane in 0..32 {
                let t = 32 * g + lane;
                if t >= tokens {
                    break;
                }
                let value = values[t * n + i].wrapping_add(c.bias) as u32;
                for (b, p) in plane.iter_mut().enumerate().take(c.bits as usize) {
                    *p |= ((value >> b) & 1) << lane;
                }
            }
            for (b, &p) in plane.iter().enumerate().take(c.bits as usize) {
                let at = (c.start as usize + b) * words + g;
                assert!(at < limit);
                unsafe { dst.0.add(at).write(p) };
            }
        }
    });
}

pub fn ordinary(c: &crate::positive_cone::Cone, out: &mut [u32], routed: &[bool]) {
    assert_eq!(out.len(), c.bits * c.lanes() / 32);
    timed(3, || {
        bit_planes(
            &c.cells,
            &c.values,
            out,
            c.tokens.len(),
            c.lanes() / 32,
            routed,
        )
    });
}

fn weight_planes(w: &[i8], out: &mut [u32], width: usize) {
    let per = width / 32;
    out.par_chunks_mut(4 * per)
        .zip(w.par_chunks(width))
        .for_each(|(dst, row)| {
            dst.fill(0);
            for (i, &v) in row.iter().enumerate() {
                for b in 0..4 {
                    dst[b * per + i / 32] |= ((v as u32 >> b) & 1) << (i % 32);
                }
            }
        });
}

fn fold_remote(r: &mut Remote, bits: &[u32], terms: &[i32], out: &mut [i32], rings: usize) {
    let h = rings * D;
    let words = rings * 8;
    assert_eq!(bits.len(), terms.len() / 48 * words);
    assert_eq!(out.len(), (terms.len() / 48).div_ceil(32) * h);
    for ((group, challenge), dst) in bits
        .chunks(32 * words)
        .zip(terms.chunks(32 * 48))
        .zip(out.chunks_exact_mut(h))
    {
        let reply = r.call(
            OP_FOLD,
            &[(challenge.len() / 48) as u64, rings as u64],
            &[bytes(group), bytes(challenge)],
        );
        assert_eq!(reply[0].len(), h * 4);
        for (v, bytes) in dst.iter_mut().zip(reply[0].chunks_exact(4)) {
            *v = i32::from_le_bytes(bytes.try_into().unwrap());
        }
    }
}

/// Signed negacyclic fold of 32-column groups, one 256-coefficient ring each.
fn fold_bits(
    bits: &[u32],
    terms: &[i32],
    out: &mut [i32],
    rings: usize,
    q: usize,
    ct: bool,
    live: &[u8],
) {
    out.par_chunks_mut(D).enumerate().for_each(|(index, dst)| {
        let (group, position) = (index / rings, index % rings);
        let mut acc = [0i32; D];
        for i in group * 32..q.min((group + 1) * 32) {
            let ring = i * rings + position;
            if !ring_live(bits, ring, ct, live) {
                continue;
            }
            let w = &bits[ring * 8..ring * 8 + 8];
            let b: [i32; D] = std::array::from_fn(|j| ((w[j / 32] >> (j % 32)) & 1) as i32);
            for &s in &terms[48 * i..48 * i + 48] {
                let shift = (s & 255) as usize;
                let sign = s >> 8;
                for j in shift..D {
                    acc[j] += sign * b[j - shift];
                }
                for j in 0..shift {
                    acc[j] -= sign * b[D + j - shift];
                }
            }
        }
        dst.copy_from_slice(&acc);
    });
}

// ---------------------------------------------------------------------------
// C ABI

unsafe fn input<'a, T>(data: *const *const c_void, sizes: *const usize, i: usize) -> &'a [T] {
    let n = *sizes.add(i) / std::mem::size_of::<T>();
    std::slice::from_raw_parts((*data.add(i)).cast(), n)
}
unsafe fn output<'a, T>(data: *const *const c_void, sizes: *const usize, i: usize) -> &'a mut [T] {
    let n = *sizes.add(i) / std::mem::size_of::<T>();
    std::slice::from_raw_parts_mut((*data.add(i)) as *mut T, n)
}

#[no_mangle]
pub extern "C" fn gpu_init(_source: *const c_char) -> i32 {
    1
}

/// # Safety
/// `data` and `sizes` describe `count` live buffers laid out as `metal.rs` passes them.
#[no_mangle]
pub unsafe extern "C" fn gpu_run(
    op: i32,
    x: u32,
    _y: u32,
    data: *const *const c_void,
    sizes: *const usize,
    _count: i32,
    _output: i32,
) -> i32 {
    let ct = |i: usize| input::<u8>(data, sizes, i)[0] != 0;
    match op {
        0 => {
            let bits = input::<u32>(data, sizes, 0);
            let key = input::<u64>(data, sizes, 1);
            let out = output::<u64>(data, sizes, 3);
            let size = input::<u32>(data, sizes, 4);
            let (rings, tile) = (size[0] as usize, size[1] as usize);
            assert_eq!(tile, x as usize);
            let (ct, live) = (ct(5), input::<u8>(data, sizes, 6));
            let cols = out.len() / (tile * C);
            let total = (cols * rings) as u64;
            let active = (0..cols * rings)
                .into_par_iter()
                .filter(|&i| ring_live(bits, i, ct, live))
                .count() as u64;
            RINGS.fetch_add(total, Relaxed);
            RINGS_SKIPPED.fetch_add(total - active, Relaxed);
            timed(0, || match remote() {
                Some(r) if r.lock().unwrap().commit => {
                    let mut r = r.lock().unwrap();
                    REMOTE_CALLS[0].fetch_add(1, Relaxed);
                    commit_remote(&mut r, bits, key, out, rings, tile, ct, live);
                    if r.check {
                        let mut reference = vec![0; out.len()];
                        commit_host(bits, key, &mut reference, rings, tile, ct, live);
                        assert!(
                            reference == *out,
                            "kernel service commitment differs from host"
                        );
                    }
                }
                _ => commit_host(bits, key, out, rings, tile, ct, live),
            });
        }
        1 => {
            let bits = input::<u32>(data, sizes, 0);
            let out = output::<u32>(data, sizes, 1);
            timed(1, || match remote() {
                Some(r) if r.lock().unwrap().gram => {
                    let mut r = r.lock().unwrap();
                    REMOTE_CALLS[1].fetch_add(1, Relaxed);
                    gram_remote(&mut r, bits, out);
                    if r.check {
                        let mut reference = vec![0; out.len()];
                        gram_host(bits, &mut reference);
                        assert!(
                            reference == *out,
                            "kernel service Gram matrix differs from host"
                        );
                    }
                }
                _ => gram_host(bits, out),
            });
        }
        2 => {
            let bits = input::<u32>(data, sizes, 0);
            let key = input::<u32>(data, sizes, 1);
            let out = output::<i32>(data, sizes, 2);
            let n = input::<u32>(data, sizes, 3)[0] as usize;
            let (ct, live) = (ct(4), input::<u8>(data, sizes, 5));
            timed(2, || match remote() {
                Some(r) if r.lock().unwrap().bin1 => {
                    let mut r = r.lock().unwrap();
                    REMOTE_CALLS[2].fetch_add(1, Relaxed);
                    bin1_remote(&mut r, bits, key, out, n);
                    if r.check {
                        let mut reference = vec![0; out.len()];
                        bin1_host(bits, key, &mut reference, n, ct, live);
                        assert!(
                            reference == *out,
                            "kernel service Bin1 projection differs from host"
                        );
                    }
                }
                _ => bin1_host(bits, key, out, n, ct, live),
            });
        }
        3 => {
            let cells = input::<Cell>(data, sizes, 0);
            let values = input::<i32>(data, sizes, 1);
            let out = output::<u32>(data, sizes, 2);
            let shape = input::<u32>(data, sizes, 3);
            assert_eq!(shape[0] as usize, cells.len());
            timed(3, || {
                bit_planes(
                    cells,
                    values,
                    out,
                    shape[1] as usize,
                    shape[2] as usize,
                    &[],
                )
            });
        }
        4 => {
            let w = input::<i8>(data, sizes, 0);
            let out = output::<u32>(data, sizes, 1);
            let size = input::<u32>(data, sizes, 2);
            timed(4, || weight_planes(w, out, size[1] as usize));
        }
        6 => {
            let bits = input::<u32>(data, sizes, 0);
            let terms = input::<i32>(data, sizes, 1);
            let out = output::<i32>(data, sizes, 2);
            let shape = input::<u32>(data, sizes, 3);
            let (ct, live) = (ct(4), input::<u8>(data, sizes, 5));
            let (rings, q) = (shape[0] as usize, shape[1] as usize);
            timed(6, || match remote() {
                Some(r) if r.lock().unwrap().fold => {
                    let mut r = r.lock().unwrap();
                    REMOTE_CALLS[6].fetch_add(1, Relaxed);
                    fold_remote(&mut r, bits, terms, out, rings);
                    if r.check {
                        let mut reference = vec![0; out.len()];
                        fold_bits(bits, terms, &mut reference, rings, q, ct, live);
                        assert!(reference == *out, "kernel service fold differs from host");
                    }
                }
                _ => fold_bits(bits, terms, out, rings, q, ct, live),
            });
        }
        _ => return 0,
    }
    1
}

struct Slab(Vec<u64>);

/// # Safety
/// `ptr` must be writable. The returned handle is released with `gpu_drop`.
#[no_mangle]
pub unsafe extern "C" fn gpu_alloc(n: usize, ptr: *mut *mut Pair) -> *mut c_void {
    let mut slab = Box::new(Slab(vec![0u64; n.div_ceil(8).max(1)]));
    *ptr = slab.0.as_mut_ptr().cast();
    Box::into_raw(slab).cast()
}

/// # Safety
/// `b` must come from `gpu_alloc` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn gpu_drop(b: *mut c_void) {
    drop(Box::from_raw(b.cast::<Slab>()));
}

/// One quadratic sumcheck round over a table of pairs: optionally interpolate
/// neighbours at `r` (to `dst`, or in place), and return the two sums the next
/// message needs in the first scratch entry.
///
/// # Safety
/// The three handles come from `gpu_alloc`, and the caller holds them exclusively.
#[no_mangle]
pub unsafe extern "C" fn gpu_round(
    src: *mut c_void,
    dst: *mut c_void,
    scratch: *mut c_void,
    r: *const F,
    n: u32,
    fold: u32,
    groups: u32,
) -> i32 {
    let table = |h: *mut c_void| Shared((*h.cast::<Slab>()).0.as_mut_ptr().cast::<Pair>());
    let (src, dst, sums) = (table(src), table(dst), table(scratch));
    let r = *r;
    let n = n as usize;
    let step = 1 + (fold >> 2) as usize;
    let action = fold & 3;
    let length = if action != 0 { n.div_ceil(2) } else { n };
    let lerp = |a: Pair, b: Pair| [a[0].lerp(b[0], r), a[1].lerp(b[1], r)];
    let total = timed(5, || {
        (0..length.div_ceil(2))
            .into_par_iter()
            .with_min_len(1024)
            .fold(
                || [ZERO; 2],
                |mut s, i| {
                    let (src, dst) = (src, dst);
                    let get = |j: usize| {
                        if j < n {
                            *src.0.add(j * step)
                        } else {
                            [ZERO; 2]
                        }
                    };
                    let (a, b) = if action != 0 {
                        let l = 4 * i;
                        let second = l + 2 < n;
                        let a = lerp(get(l), get(l + 1));
                        let b = if second {
                            lerp(get(l + 2), get(l + 3))
                        } else {
                            [ZERO; 2]
                        };
                        if action == 2 {
                            src.0.add(l * step).write(a);
                            if second {
                                src.0.add((l + 2) * step).write(b);
                            }
                        } else {
                            dst.0.add(2 * i).write(a);
                            if second {
                                dst.0.add(2 * i + 1).write(b);
                            }
                        }
                        (a, b)
                    } else {
                        (get(2 * i), get(2 * i + 1))
                    };
                    s[0] += a[0] * a[1];
                    s[1] += (b[0] - a[0]) * (b[1] - a[1]);
                    s
                },
            )
            .reduce(|| [ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    });
    for g in 0..groups as usize {
        sums.0.add(g).write(if g == 0 { total } else { [ZERO; 2] });
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Coins;

    #[test]
    fn bit_fold_groups() {
        use crate::ntt::Challenge;
        let mut rng = Coins::new(&[11; 32]);
        let (columns, rings) = (35, 19);
        let packed: Vec<_> = (0..columns * rings * 8)
            .map(|_| rng.word() as u32)
            .collect();
        let challenges = Challenge::batch(&mut rng, columns);
        let terms: Vec<_> = challenges
            .iter()
            .flat_map(|c| c.terms.iter().map(|&(j, s)| j as i32 + 256 * s as i32))
            .collect();
        let mut expected = vec![0; 2 * rings * D];
        fold_bits(&packed, &terms, &mut expected, rings, columns, false, &[]);
        let mut total = vec![0i64; rings * D];
        for group in expected.chunks_exact(rings * D) {
            for (x, &y) in total.iter_mut().zip(group) {
                *x += i64::from(y);
            }
        }
        assert_eq!(
            crate::metal::fold_bits(&packed, rings * D, &challenges, None),
            total
        );
        if remote().is_some() {
            assert!(REMOTE_CALLS[6].load(Relaxed) > 0);
        }
    }

    #[test]
    fn inverse_transform_and_limbs_round_trip() {
        let mut rng = Coins::new(&[5; 32]);
        let freq: Vec<u64> = (0..C).map(|_| rng.base()).collect();
        for image in freq.chunks_exact(D) {
            assert_eq!(forward(&intt(image)), image);
        }
        // A ring holding the constant polynomial 1 sums to the key itself.
        let limbs = key_limbs(&freq);
        let sums: Vec<i64> = limbs.iter().map(|&x| i64::from(x)).collect();
        let mut back = vec![0; C];
        recombine(&sums, &mut back);
        assert_eq!(back, freq);
    }
}

/// Digit columns and root blocks use the same ring convolution as the bit
/// columns. The preimages are signed, so split them into three balanced
/// radix-255 limbs where negation is closed in i8.
fn signed_commit(key: &[u64], cols: &[&[i64]], sparse: bool) -> Option<Vec<Vec<u64>>> {
    let mut r = remote()?.lock().unwrap();
    if !r.outer {
        return None;
    }
    let id = r.key_id(key);
    let mut images = Vec::with_capacity(cols.len());
    for batch in cols.chunks(128) {
        let result = timed(8, || {
            let mut pairs = vec![];
            let mut digits = vec![];
            for (i, col) in batch.iter().enumerate() {
                assert_eq!(col.len() % D, 0);
                assert!(col.len() * RANK <= key.len());
                for (j, ring) in col.chunks_exact(D).enumerate() {
                    if sparse && ring.iter().all(|&x| x == 0) {
                        continue;
                    }
                    pairs.extend([i as u32, j as u32]);
                    let base = digits.len();
                    digits.resize(base + 3 * D, 0i8);
                    for (k, &x) in ring.iter().enumerate() {
                        let mut y = x;
                        for l in 0..3 {
                            let d = (y + 127).rem_euclid(255) - 127;
                            digits[base + l * D + k] = d as i8;
                            y = (y - d) / 255;
                        }
                        assert_eq!(y, 0, "signed limb range");
                    }
                }
            }
            REMOTE_CALLS[8].fetch_add(1, Relaxed);
            let reply = r.call(
                OP_OUTER,
                &[id, batch.len() as u64, (pairs.len() / 2) as u64],
                &[bytes(&pairs), bytes(&digits)],
            );
            assert_eq!(reply[0].len(), batch.len() * C * LIMBS * 8);
            reply[0]
                .par_chunks_exact(C * LIMBS * 8)
                .map(|part| {
                    let sums: Vec<_> = part
                        .chunks_exact(8)
                        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                        .collect();
                    let mut out = vec![0; C];
                    recombine(&sums, &mut out);
                    out
                })
                .collect::<Vec<_>>()
        });
        if r.check {
            for (col, image) in batch.iter().zip(&result) {
                let mut want = vec![0; C];
                for (poly, k) in col.chunks_exact(D).zip(key.chunks_exact(C)) {
                    let f = ntt(poly);
                    for j in 0..C {
                        want[j] = red(want[j] + mul(f[j % D], k[j]));
                    }
                }
                assert!(want == *image, "outer commitment differs from host");
            }
        }
        images.extend(result);
    }
    Some(images)
}

pub fn outer(key: &[u64], cols: &[Vec<i64>], sparse: bool) -> Option<Vec<Vec<u64>>> {
    signed_commit(
        key,
        &cols.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        sparse,
    )
}

pub fn root(key: &[u64], mix: &[u64], x: &[i64], block: usize, sparse: bool) -> Option<Vec<u64>> {
    let blocks = signed_commit(key, &x.chunks(block).collect::<Vec<_>>(), sparse)?;
    let mut out = vec![0; C];
    for (image, k) in blocks.iter().zip(mix.chunks_exact(C)) {
        for j in 0..C {
            out[j] = red(out[j] + mul(image[j], k[j]));
        }
    }
    Some(out)
}

// The Q4TEXT outer stream is already in balanced radix-65536. Retain this
// representation across the socket and reduce the signed NTT images on GPU.
pub fn packed_root(key: &crate::ntt::Key, mix: &[u64], digits: &[i64]) -> Option<Vec<u64>> {
    let mut r = remote()?.lock().unwrap();
    if !r.outer || !r.packed || key.n != crate::ntt::BLOCK {
        return None;
    }
    let rings = key.n / D;
    let columns = digits.len() / key.n;
    assert_eq!(digits.len(), columns * key.n);
    assert_eq!(mix.len(), columns * C);
    let identity = (key.a.as_ptr() as usize, key.n);
    let first = r.digit_key != Some(identity);
    if first {
        r.call(
            OP_DIGIT_KEY,
            &[rings as u64],
            &[bytes(&key.a), bytes(twiddles())],
        );
        r.digit_key = Some(identity);
    }
    let mut out = vec![0; C];
    timed(8, || {
        let raw: Vec<_> = digits
            .iter()
            .map(|&d| i16::try_from(d).expect("balanced digit"))
            .collect();
        let reply = r.call(OP_DIGIT, &[columns as u64, rings as u64], &[bytes(&raw)]);
        REMOTE_CALLS[8].fetch_add(1, Relaxed);
        assert_eq!(reply.len(), 1);
        assert_eq!(reply[0].len(), columns * C * 8);
        for (i, (row, factors)) in reply[0]
            .chunks_exact(C * 8)
            .zip(mix.chunks_exact(C))
            .enumerate()
        {
            let image: Vec<_> = row
                .chunks_exact(8)
                .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
                .collect();
            if r.check || (first && i == 0) {
                assert_eq!(
                    image,
                    key.commit(&digits[i * key.n..(i + 1) * key.n]),
                    "packed root differs from host"
                );
            }
            for ((dst, &x), &m) in out.iter_mut().zip(&image).zip(factors) {
                assert!(x < P, "noncanonical packed root");
                *dst = red(*dst + mul(x, m));
            }
        }
    });
    Some(out)
}
