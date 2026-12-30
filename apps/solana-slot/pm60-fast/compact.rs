use super::*;
use std::{ffi::c_void, io::Write, mem::size_of_val};

extern "C" {
    fn malloc(n: usize) -> *mut c_void;
    fn free(p: *mut c_void);
    fn LZ4_compress_default(src: *const u8, dst: *mut u8, n: i32, max: i32) -> i32;
}

// The instrumented interpreter owns exclusive, growable buffers. No Metal
// allocation or GPU context is needed on the replay machine.
#[no_mangle]
unsafe extern "C" fn slot_buffer(n: usize, data: *mut *mut u64) -> *mut c_void {
    let p = malloc(n);
    *data = p.cast();
    p
}
#[no_mangle]
unsafe extern "C" fn slot_release(p: *mut c_void) {
    free(p)
}

const PAGE: usize = 65536;
const MASK: u64 = (1 << 21) - 1;

#[derive(Default)]
struct Section {
    count: usize,
    width: usize,
    pages: Vec<Vec<u8>>,
}

// Only fixed arrays of integers with no padding are serialized below.
fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}
fn section<T: Sync>(rows: &[T], transpose: bool) -> Section {
    let width = std::mem::size_of::<T>();
    let bytes = bytes_of(rows);
    let pages = (0..bytes.len().div_ceil(PAGE))
        .into_par_iter()
        .map(|page| {
            let lo = page * PAGE;
            let hi = (lo + PAGE).min(bytes.len());
            let mut buf = vec![0; hi - lo];
            let raw = if transpose {
                for (j, d) in buf.iter_mut().enumerate() {
                    let i = lo + j;
                    *d = bytes[(i % rows.len()) * width + i / rows.len()];
                }
                &buf[..]
            } else {
                &bytes[lo..hi]
            };
            let mut out = vec![0; raw.len()];
            let n = unsafe {
                LZ4_compress_default(
                    raw.as_ptr(),
                    out.as_mut_ptr(),
                    raw.len() as i32,
                    out.len() as i32,
                )
            };
            if n == 0 || n as usize == raw.len() {
                return raw.to_vec();
            }
            out.truncate(n as usize);
            out
        })
        .collect();
    Section {
        count: rows.len(),
        width,
        pages,
    }
}

// Runs include the final control transfer. Split on meter resets, traps,
// nested invocations and discontinuities as well as jumps and calls.
fn runs(s: &execution::Stats) -> Vec<[u32; 5]> {
    let mut out = Vec::with_capacity(s.steps as usize / 5);
    for t in &s.traces {
        let f = t.fetched.rows();
        let mut start = 0;
        for (i, &[word, state]) in f.iter().enumerate() {
            let pc = state & MASK;
            let next = (state >> 21) & MASK;
            let left = (state >> 42) & MASK;
            let op = word & 255;
            let end = state >> 63 != 0;
            let jump = matches!(op & 7, 5 | 6);
            let off = (word >> 16) as i16 as i64;
            let fall = pc + 1 + u64::from(op == 0x18);
            assert!(left < MASK);
            assert!(
                end || matches!(op, 0x85 | 0x8d | 0x95)
                    || (next == fall && op != 5)
                    || (jump && next == fall.wrapping_add_signed(off))
            );
            if !jump
                && !end
                && i + 1 < f.len()
                && next == f[i + 1][1] & MASK
                && left == ((f[i + 1][1] >> 42) & MASK) + 1
            {
                continue;
            }
            let n = i - start + 1;
            let first = f[start][1] & MASK;
            assert!(n < 2048 && pc + 1 >= first + n as u64);
            out.push([
                (first | ((n as u64) << 21)) as u32,
                pc as u32,
                next as u32,
                (left | ((end as u64) << 21)) as u32,
                (op | ((off as u16 as u64) << 8)) as u32,
            ]);
            start = i + 1;
        }
        assert_eq!(start, f.len());
    }
    out
}

fn memory(s: &execution::Stats) -> Vec<[u64; 2]> {
    let mut out = Vec::with_capacity(s.memory);
    let mut last = [0u32; 5];
    for t in &s.traces {
        if out.len() % 256 == 0 {
            last = [0; 5]
        }
        out.push([0, 0]);
        for &[p, v] in t.accesses.rows() {
            if out.len() % 256 == 0 {
                last = [0; 5]
            }
            if p == 0 {
                out.push([0, 0]);
                continue;
            }
            let op = p >> 56;
            let region = ((p >> 32) & 255) as usize;
            assert!(region < 5 && (region > 1 || op & 7 == 1));
            let addr = p as u32;
            let d = addr.wrapping_sub(last[region]);
            last[region] = addr;
            let width = [32, 16, 8, 64][(op as usize >> 3) & 3];
            let value = v & (!0u64 >> (64 - width));
            out.push([d as u64 | ((region as u64) << 32) | (op << 40), value]);
        }
    }
    out
}
fn counts(s: &execution::Stats) -> Vec<[u32; 3]> {
    s.traces
        .par_iter()
        .fold(
            || vec![[0u32; 3]; 65536],
            |mut table, t| {
                for &[mut x, mut y, _, op] in t.arithmetic.rows() {
                    let code = op >> 4;
                    if matches!(code, 2 | 3 | 9 | 13) {
                        continue;
                    }
                    let n = if op & 7 == 4 { 4 } else { 8 };
                    let shift = matches!(code, 6 | 7 | 12);
                    if code == 8 {
                        y = x
                    }
                    if code == 8 || code == 11 {
                        x = 0
                    }
                    let bits = (y % (n * 8)) as i32;
                    let fill = if code == 12 && x >> (n * 8 - 1) & 1 != 0 {
                        255
                    } else {
                        0
                    };
                    let get = |i: i32| {
                        if (0..n as i32).contains(&i) {
                            (x >> (8 * i)) as u8
                        } else {
                            fill
                        }
                    };
                    let mut add = |a: u8, b: u8| {
                        let row = &mut table[256 * (a as usize) + b as usize];
                        row[shift as usize] += 1;
                        row[2] += 1;
                    };
                    for i in 0..n as i32 {
                        if shift {
                            let dir = if code == 6 { -1 } else { 1 };
                            let j = i + dir * (bits / 8);
                            add(get(j), (bits % 8) as u8);
                            if bits % 8 != 0 {
                                add(get(j + dir), 8 - (bits % 8) as u8)
                            }
                        } else {
                            add(get(i), (y >> (8 * i)) as u8)
                        }
                    }
                }
                table
            },
        )
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                for i in 0..3 {
                    x[i] += y[i]
                }
            }
            a
        })
        .unwrap()
}

fn blake(s: &execution::Stats) -> (Vec<Section>, [u8; 32]) {
    let iv = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut messages = Vec::<[u32; 16]>::with_capacity(s.b3.len());
    let mut ctrl = Vec::with_capacity(s.b3.len());
    let mut chains = Vec::<[u32; 10]>::new();
    let mut prior = [0u32; 8];
    let mut roots = Vec::new();
    let mut h = blake3::Hasher::new();
    for (i, r) in s.b3.iter().enumerate() {
        assert_eq!(&r[8..12], &iv[..4]);
        assert!(r[12] < (1 << 20) && r[13] == 0 && r[14] <= 64 && r[15] < 32);
        let root = r[15] & 8 != 0;
        if root && r[12] == 0 {
            roots.push(i)
        }
        ctrl.push(r[12] | (r[14] << 20) | (r[15] << 27));
        messages.push(r[16..32].try_into().unwrap());
        if i == 0 || r[..8] != prior || chains.last().unwrap()[1] >= 16 {
            let mut start = [0; 10];
            start[0] = i as u32;
            if r[..8] != iv {
                start[2..].copy_from_slice(&r[..8])
            }
            chains.push(start);
        }
        chains.last_mut().unwrap()[1] += 1;
        for k in 0..8 {
            prior[k] = r[32 + k] ^ r[40 + k]
        }
        h.update(bytes_of(&r[32..]));
    }
    // The nonempty sides of the journal occur in XOF order. Retain only
    // the index, then reconstruct all 1,024 contributions per side on GPU.
    let mut indices = Vec::new();
    let mut it = roots.into_iter();
    for record in s.lt.chunks_exact(256) {
        let mut pair = [u32::MAX; 2];
        for side in 0..2 {
            if record.iter().all(|row| row[1 + side] == 0) {
                continue;
            }
            let start = it.next().unwrap();
            pair[side] = start as u32;
            for (i, row) in record.iter().enumerate() {
                let r = &s.b3[start + i / 8];
                assert_eq!(r[12], (i / 8) as u32);
                assert_ne!(r[15] & 8, 0);
                let word = |j: usize| r[32 + j] ^ if j < 8 { r[40 + j] } else { r[j - 8] };
                let j = (i % 8) * 2;
                assert_eq!(row[1 + side], word(j) as u64 | ((word(j + 1) as u64) << 32));
            }
        }
        indices.push(pair);
    }
    assert!(it.next().is_none());
    (
        vec![
            section(&messages, false),
            section(&ctrl, false),
            section(&chains, false),
            section(&indices, false),
        ],
        *blake3::Hasher::finalize(&h).as_bytes(),
    )
}
pub fn emit(
    dest: &Path,
    slot: u64,
    header: &[u8],
    body: &[u8],
    s: &execution::Stats,
    wide: &finality::Arithmetic,
    publish: bool,
) -> serde_json::Value {
    let sha = ledger::take_rows();
    drop(ledger::take_paths());
    let mut digest = blake3::Hasher::new();
    let inputs: Vec<[u32; 24]> = sha
        .iter()
        .map(|r| {
            digest.update(bytes_of(&r[24..]));
            r[..24].try_into().unwrap()
        })
        .collect();
    let products: Vec<[u64; 24]> = wide
        .wide
        .iter()
        .map(|r| r[..24].try_into().unwrap())
        .collect();
    let ((mut sections, b3hash), (runs, (mem, table))) = rayon::join(
        || blake(s),
        || {
            rayon::join(
                || section(&runs(s), true),
                || rayon::join(|| section(&memory(s), true), || counts(s)),
            )
        },
    );
    let lookups: u64 = table.iter().map(|r| r[2] as u64).sum();
    sections.extend([
        section(&inputs, false),
        runs,
        mem,
        section(&products, false),
        section(&s.counters, false),
        section(&s.fees, false),
        section(&s.ports, false),
        section(&table, false),
        section(&wide.quorum, false),
        section(&s.privileges, false),
    ]);
    let mut blob = b"SLIN60A1".to_vec();
    blob.extend(slot.to_le_bytes());
    blob.extend(s.steps.to_le_bytes());
    blob.extend(b3hash);
    blob.extend(blake3::Hasher::finalize(&digest).as_bytes());
    blob.extend(blake3::hash(&[header, body].concat()).as_bytes());
    let mut sizes = Vec::new();
    for part in sections {
        let start = blob.len();
        for n in [part.count, part.width, part.pages.len()] {
            blob.extend(u32::try_from(n).unwrap().to_le_bytes())
        }
        for page in &part.pages {
            blob.extend((page.len() as u32).to_le_bytes())
        }
        for page in part.pages {
            blob.extend_from_slice(&page)
        }
        sizes.push([part.count, part.width, blob.len() - start]);
    }
    blob.extend(*blake3::hash(&blob).as_bytes());
    if publish {
        for (ext, bytes) in [("header", header), ("prefix", body), ("compact", &blob)] {
            let path = dest.join(format!(".{slot}.{ext}.{}", std::process::id()));
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .unwrap();
            f.write_all(bytes).unwrap();
            drop(f);
            fs::rename(path, dest.join(format!("{slot}.{ext}"))).unwrap();
        }
    }
    json!({"bytes":blob.len(),"sections":sizes,"byte_lookups":lookups})
}
