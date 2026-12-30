//! Eight-column XDNA 2 GEMM. The child owns HRX for the engine lifetime.
//! At most two shared tiles exist. Packing tile i+1, consuming i-1 and
//! executing i use disjoint slots and never move witnesses through a pipe.
use crate::{
    composite::{Batch, Lane, PanelWorker},
    panel::{Products, Session, PROJECTIONS},
    product, trace, Isa,
};
use spliff_prover::TableInputStream;
use std::{
    fs::OpenOptions,
    io::{self, Read, Write},
    os::unix::{fs::OpenOptionsExt, io::AsRawFd},
    process::{Child, Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

const N: usize = 256;
const K: usize = 16384;
const MATRIX: usize = N * K;
const PITCH: usize = 2 * MATRIX + 4 * N * N;
const TILES: usize = 2 * PITCH;

struct Mapping(*mut i8);
// Only accessed through the runner mutex. The child owns a slot from
// submission through acknowledgement, with no Rust references live.
unsafe impl Send for Mapping {}
impl Drop for Mapping {
    fn drop(&mut self) {
        const _: () = assert!(TILES % std::mem::size_of::<u64>() == 0);
        // SAFETY: `self.0` is page-aligned with length `TILES` bytes;
        // `Runner::drop` waits for the child before `mapping` drops.
        unsafe {
            let ptr = self.0.cast::<u64>();
            for i in 0..TILES / std::mem::size_of::<u64>() {
                std::ptr::write_volatile(ptr.add(i), 0);
            }
            libc::munmap(self.0.cast(), TILES);
        }
    }
}
struct Runner {
    child: Child,
    mapping: Mapping,
    failed: bool,
}
impl Drop for Runner {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        if self.failed {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}
impl Runner {
    fn start() -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE)
            .open("/dev/shm")?;
        file.set_len(TILES as u64)?;
        let fd = file.as_raw_fd();
        // SAFETY: fresh file of this exact length. Neither process truncates it.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                TILES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let mapping = Mapping(ptr.cast());
        let python = std::env::var_os("SPLIFF_XDNA2_PYTHON").unwrap_or_else(|| "python3".into());
        let child = Command::new(python)
            .current_dir("/")
            .args(["-B", "-u", "-c", include_str!("../xdna2/aie_worker.py")])
            .arg(format!("/proc/{}/fd/{fd}", std::process::id()))
            .arg(N.to_string())
            .arg(K.to_string())
            .env("NPU_RUNTIME", "hrx")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut runner = Self {
            child,
            mapping,
            failed: true,
        };
        runner.wait(b'R', 180_000)?;
        runner.failed = false;
        Ok(runner)
    }
    fn wait(&mut self, expected: u8, timeout: i32) -> io::Result<()> {
        let pipe = self.child.stdout.as_mut().unwrap();
        let mut poll = libc::pollfd {
            fd: pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let deadline = Instant::now() + Duration::from_millis(timeout.max(0) as u64);
        loop {
            let remaining = deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
                .min(i32::MAX as u128) as i32;
            // SAFETY: one live descriptor, valid for this call.
            match unsafe { libc::poll(&mut poll, 1, remaining) } {
                -1 => {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err);
                }
                0 => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "XDNA worker timeout",
                    ))
                }
                _ => break,
            }
        }
        let mut ack = [0];
        pipe.read_exact(&mut ack)?;
        if ack[0] != expected {
            return Err(io::Error::other("wrong XDNA buffer acknowledgement"));
        }
        Ok(())
    }

    fn tiles(
        &mut self,
        count: usize,
        mut fill: impl FnMut(usize, &mut [i8], &mut [i8]),
        mut take: impl FnMut(usize, &[i32]),
    ) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("XDNA runner failed"));
        }
        self.failed = true;
        for i in 0..count + 2 {
            let slot = (i % 2) as u8;
            // SAFETY: two page-aligned strides. We only read after the child
            // signals completion and release all slices before handing it back.
            let base = unsafe { self.mapping.0.add(slot as usize * PITCH) };
            if i >= 2 {
                self.wait(slot, 10_000)?;
                let output = unsafe {
                    std::slice::from_raw_parts(base.add(2 * MATRIX).cast::<i32>(), N * N)
                };
                take(i - 2, output);
            }
            if i < count {
                let data = unsafe { std::slice::from_raw_parts_mut(base, 2 * MATRIX) };
                let (a, b) = data.split_at_mut(MATRIX);
                fill(i, a, b);
                self.child.stdin.as_mut().unwrap().write_all(&[slot])?;
            }
        }
        self.failed = false;
        Ok(())
    }

    // A, B are row-major packed bit vectors. For Bin1, form J+ - J-
    // before the GEMM, including cancellations, instead of two matmuls.
    fn counts(
        &mut self,
        left: &[u32],
        right: &[u32],
        stride: usize,
        signed: bool,
    ) -> io::Result<Vec<i32>> {
        let m = left.len() / stride / if signed { 2 } else { 1 };
        let n = right.len() / stride;
        assert!(m <= N && n <= N);
        let mut out = vec![0; m * n];
        let (pos, neg) = left.split_at(m * stride);
        self.tiles(
            stride.div_ceil(K / 32),
            |tile, a, b| {
                let first = tile * K / 32;
                let len = (stride - first).min(K / 32);
                for (src, dst, minus) in [(pos, a, neg), (right, b, &[][..])] {
                    let rows = src.len() / stride;
                    dst[rows * K..].fill(0);
                    for (r, row) in dst.chunks_exact_mut(K).take(rows).enumerate() {
                        let start = r * stride + first;
                        let sub = if minus.is_empty() {
                            None
                        } else {
                            Some(&minus[start..start + len])
                        };
                        expand(&src[start..start + len], sub, &mut row[..len * 32]);
                        row[len * 32..].fill(0);
                    }
                }
            },
            |_, c| {
                for (dst, row) in out.chunks_exact_mut(n).zip(c.chunks_exact(N)) {
                    for (v, x) in dst.iter_mut().zip(row) {
                        *v += x;
                    }
                }
            },
        )?;
        Ok(out)
    }
}

fn expand(words: &[u32], minus: Option<&[u32]>, dst: &mut [i8]) {
    assert_eq!(dst.len(), words.len() * 32);
    assert!(minus.is_none_or(|m| m.len() == words.len()));
    // SAFETY: Xdna2::try_new checks AVX-512BW. The final 32 bits, if
    // present, are written with a masked store.
    unsafe { expand_avx512(words, minus, dst) }
}
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn expand_avx512(words: &[u32], minus: Option<&[u32]>, dst: &mut [i8]) {
    use std::arch::x86_64::*;
    for j in (0..words.len()).step_by(2) {
        let bits =
            |s: &[u32]| u64::from(s[j]) | (u64::from(s.get(j + 1).copied().unwrap_or(0)) << 32);
        let mut v = _mm512_maskz_set1_epi8(bits(words), 1);
        if let Some(neg) = minus {
            v = _mm512_sub_epi8(v, _mm512_maskz_set1_epi8(bits(neg), 1));
        }
        let valid = if j + 1 == words.len() {
            u32::MAX as u64
        } else {
            u64::MAX
        };
        _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(j * 32), valid, v);
    }
}

#[derive(Clone)]
pub struct Xdna2(std::sync::Arc<Mutex<Runner>>);
impl Xdna2 {
    pub fn try_new() -> Result<Self, String> {
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512f") {
            return Err("XDNA packer requires AVX-512BW".into());
        }
        if !std::path::Path::new("/dev/accel/accel0").exists() {
            return Err("no XDNA accel0".into());
        }
        Runner::start()
            .map(|r| Self(std::sync::Arc::new(Mutex::new(r))))
            .map_err(|e| format!("HRX startup: {e}"))
    }

    /// Q4TEXT02 weights use signed low-nibble-first int4, activations
    /// store x+128. Return [weight row, token] signed INT32 products.
    pub fn expert(&self, weights: &[u8], inputs: &[u8], width: usize) -> Result<Vec<i32>, String> {
        if !(2..=K).contains(&width)
            || width % 2 != 0
            || weights.is_empty()
            || inputs.is_empty()
            || !weights.len().is_multiple_of(width / 2)
            || !inputs.len().is_multiple_of(width)
        {
            return Err("invalid Q4 expert shape".into());
        }
        let (m, n) = (weights.len() / (width / 2), inputs.len() / width);
        let mut out = vec![0; m.checked_mul(n).ok_or("expert output too large")?];
        let mut runner = self.0.lock().map_err(|_| "XDNA mutex poisoned")?;
        let col_tiles = n.div_ceil(N);
        let offsets = |i: usize| (i / col_tiles * N, i % col_tiles * N);
        runner
            .tiles(
                m.div_ceil(N) * col_tiles,
                |tile, a, b| {
                    let (row, col) = offsets(tile);
                    a.fill(0);
                    b.fill(0);
                    for (d, src) in a
                        .chunks_exact_mut(K)
                        .zip(weights[row * (width / 2)..].chunks_exact(width / 2))
                    {
                        for (pair, &v) in d.chunks_exact_mut(2).zip(src) {
                            pair[0] = (v << 4) as i8 >> 4;
                            pair[1] = v as i8 >> 4;
                        }
                    }
                    for (d, src) in b
                        .chunks_exact_mut(K)
                        .zip(inputs[col * width..].chunks_exact(width))
                    {
                        for (x, &v) in d.iter_mut().zip(src) {
                            *x = (v ^ 128) as i8;
                        }
                    }
                },
                |tile, c| {
                    let (row, col) = offsets(tile);
                    let len = N.min(n - col);
                    for (d, src) in out[row * n..].chunks_exact_mut(n).zip(c.chunks_exact(N)) {
                        d[col..col + len].copy_from_slice(&src[..len]);
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        Ok(out)
    }
}

impl PanelWorker for Xdna2 {
    fn label(&self) -> &'static str {
        "spliff-xdna2-hrx"
    }
    fn run(
        &self,
        s: &Session,
        input: &dyn TableInputStream,
        lane: &mut Lane<'_>,
    ) -> Result<(), String> {
        let isa = Isa::detect();
        let mut scratch = trace::TraceScratch::default();
        lane.process(1, |range| {
            let mut p = s.panel(range.start);
            let start = Instant::now();
            let (w, v) = trace::render_into(isa, s, &p, input, true, &mut scratch);
            let trace_ms = start.elapsed().as_secs_f64() * 1e3;
            let mut runner = self.0.lock().map_err(|_| "XDNA mutex poisoned")?;
            let (cm, bin1, gram) = std::thread::scope(|scope| -> io::Result<_> {
                let image = scope.spawn(|| s.plan.commit(isa, w, s.stride, &p.active));
                let bin1 = runner.counts(&s.j, w, s.stride, true)?;
                let gram = if v.is_empty() {
                    vec![0; p.cols * p.cols]
                } else {
                    runner.counts(v, v, s.vstride, false)?
                };
                Ok((image.join().unwrap(), bin1, gram))
            })
            .map_err(|e| e.to_string())?;
            drop(runner);
            debug_assert_eq!(bin1.len(), PROJECTIONS * p.cols);
            s.bind(&mut p, &cm, &gram, &bin1);
            // Only the dense counts need the NPU. Fold the packed columns
            // on this feeder without expanding alpha into a diagonal tile.
            let z = product::fold(isa, w, s.stride, &p.alpha);
            Ok(Batch::single(
                s,
                p,
                Products {
                    cm,
                    gram,
                    bin1,
                    z,
                    trace_ms,
                },
            ))
        })
    }
}
