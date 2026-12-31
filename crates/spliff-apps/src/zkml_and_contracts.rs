//! Routed Q4TEXT02 integer projections and small contract witnesses.
use super::*;
use spliff_core::{field::signed60, HotwireLinkSpec, PrivacyMode, P60};
use std::sync::Arc;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Mutex,
};
use zeroize::{Zeroize, Zeroizing};

mod contracts;
mod dag;
pub mod delegation;
pub mod masks;
mod optimization;
pub mod qwen4_35b;
mod router;
mod shielded;
pub use contracts::{contract, threshold_delegation, transfers, Asset, Transfer};
pub use delegation::{CustodianShare, Custody, DelegationKey, ShareImage, Threshold};
pub use masks::{m_mask, MaskRing, MaskWidth};
pub use router::RouterPrivacy;
pub(crate) use router::Decision;
use router::{EXPERTS, LAYERS, SLOTS};
pub use shielded::{
    shielded_joins, shielded_joins_with_paths, shielded_transfers, shielded_transfers_with_paths,
    shielded_join_relation, Note, ShieldedJoin, ShieldedJoinPublic, ShieldedTransfer,
};
pub const QWEN_PRIVACY: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;

#[path = "zkml_and_contracts/qwen4_descriptor.rs"]
mod layout;
#[path = "zkml_and_contracts/lut_tables.rs"]
mod tables;
const MODEL: &[u8] = include_bytes!("../fixtures/qwen4/qwen4_35b.model");
const REQUEST: &[u8] = include_bytes!("../fixtures/qwen4/qwen4_35b_64tok.req");

// Weighted integer ports. Strip powers of two before each signed byte
// so a 32-bit limb, a carry and a small LUT value all cost one term
// per nonzero digit. Combine constants before emitting the row.
#[derive(Default)]
struct Port {
    terms: Vec<(u32, i8, u8)>,
    constant: i64,
}
impl Port {
    fn add(&mut self, wire: u32, weight: impl Into<i64>) {
        if wire == 1 {
            self.constant += weight.into();
        } else {
            self.encode(wire, weight.into());
        }
    }

    fn encode(&mut self, wire: u32, mut weight: i64) {
        // Keep the original shift cap for byte-compatible relation keys.
        assert!(weight.unsigned_abs() <= 1 << 38);
        while weight != 0 {
            let shift = weight.trailing_zeros().min(34);
            let digit = (weight >> shift) as i8;
            self.terms.push((wire, digit, shift as u8));
            weight -= i64::from(digit) << shift;
        }
    }

    fn word(&mut self, base: u32, bits: u32, weight: impl Into<i64>) {
        let weight = weight.into();
        for b in 0..bits {
            self.add(base + b, weight << b);
        }
    }

    fn check(mut self, t: &mut TableSpec) {
        self.encode(1, self.constant);
        t.constraints.push(SparseRow::weighted(self.terms));
    }
}

const WIDTH: usize = 512;
const PAGE: usize = 65536;
const END: u32 = 2 + 12 * WIDTH as u32;
const HINTS: u32 = END - 2 + 64;

fn dot_table() -> TableSpec {
    let mut t = table("int4_int8_dot512", HINTS);
    let mut sum = Port::default();
    for i in 0..WIDTH as u32 {
        for a in 0..4 {
            for b in 0..8 {
                let u = 2 + i * 4 + a;
                let v = 2 + WIDTH as u32 * 4 + i * 8 + b;
                let dst = t.num_wires;
                t.num_wires += 1;
                t.forward_schedule.push(BitSliceOp::And { dst, a: u, b: v });
                t.constraints.push(SparseRow::product(vec![(dst, 1)], u, v));
                let sign = if (a == 3) ^ (b == 7) { -1 } else { 1 };
                sum.add(dst, sign << (a + b));
            }
        }
    }
    finish_dot(&mut t, sum, END);
    t
}

fn finish_dot(t: &mut TableSpec, mut sum: Port, end: u32) {
    // Even inconsistent signed endpoints give
    // |before + dot - after| < 2^32 + 512 * 128 * 128, well below 2^45.
    for (base, sign) in [(end, 1i64), (end + 32, -1)] {
        sum.word(base, 31, sign);
        sum.add(base + 31, -sign << 31);
    }
    sum.check(t);
}

// Low nibble first. Even 2048 products of magnitude 8 * 128 fit in i32.
fn dot(weights: &[u8], x: &[u8]) -> i32 {
    let (pairs, tail) = x.as_chunks::<2>();
    assert!(tail.is_empty() && weights.len() >= pairs.len());
    weights.iter().zip(pairs)
        .map(|(&w, &[lo, hi])| {
            let a = i32::from((w << 4) as i8 >> 4);
            let b = i32::from(w as i8 >> 4);
            a * (i32::from(lo) - 128) + b * (i32::from(hi) - 128)
        })
        .sum()
}

fn put_dot(r: &mut Row, weights: &[u8], x: &[u8], before: i32, after: i32) {
    // Contiguous packed weights allow a single link per hash block.
    r.bytes(weights);
    debug_assert_eq!(x.len(), WIDTH);
    for &word in x.as_chunks::<8>().0 {
        r.put(u64::from_le_bytes(word) ^ 0x8080_8080_8080_8080, 64);
    }
    r.put(before as u32 as u64, 32);
    r.put(after as u32 as u64, 32);
}

fn read(mut file: impl Read + Seek, offset: u64, n: usize) -> Result<Vec<u8>> {
    let mut data = vec![0; n];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut data)?;
    Ok(data)
}

/// The public Q4TEXT02 root is opaque. It contains no tensor data.
pub struct Packet {
    pub prompt: Vec<u32>,
    pub generated: Vec<u32>,
    pub model: &'static [u8],
}
pub fn packet() -> Result<Packet> {
    let header = layout::header(&layout::layout());
    if MODEL.len() != 14404
        || !MODEL.starts_with(&header)
        || REQUEST.len() != 272
        || !REQUEST.starts_with(b"SPREQ001")
    {
        return Err("unexpected Q4TEXT02 / SPREQ001 packet".into());
    }
    let mut data = REQUEST[8..]
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    if data.next() != Some(48) {
        return Err("wrong prompt size".into());
    }
    let prompt: Vec<_> = data.by_ref().take(48).collect();
    if data.next() != Some(16) {
        return Err("wrong output size".into());
    }
    let generated: Vec<_> = data.collect();
    if prompt.iter().chain(&generated).any(|&id| id >= 248320) {
        return Err("token out of range".into());
    }
    Ok(Packet {
        prompt,
        generated,
        model: MODEL,
    })
}

struct Matrix {
    weights: File,
    authenticated_pages: Option<Vec<Option<blake3::Hash>>>,
    ids: Arc<Vec<u8>>,
    input: u64,
    product: u64,
    width: usize,
    rows: usize,
    end: usize,
}

/// Signed W4A8 GEMM over a page of packed weights and offset-binary
/// activations. Output is row-major [weight row, activation row].
pub type ExpertKernel = Box<dyn Fn(&[u8], &[u8], usize) -> Result<Vec<i32>> + Send + Sync>;

// One rank of activations and one 64 KiB page of an active matrix,
// independent of token count and number of layers. The cache can service
// repeated, unaligned and out-of-order batches from different workers.
struct Window {
    file: File,
    rank: Option<(usize, usize)>,
    rms: u8,
    max: u8,
    x: Vec<u8>,
    out: Vec<u8>,
    page: Option<(usize, usize)>,
    weights: Vec<u8>,
    kernel: Option<ExpertKernel>,
    prefixes: Vec<i32>,
    previous: Option<(usize, i32)>,
}

impl Drop for Window {
    fn drop(&mut self) {
        self.weights.zeroize();
        self.x.zeroize();
        self.out.zeroize();
        self.prefixes.zeroize();
        if let Some((_, sum)) = &mut self.previous {
            sum.zeroize();
        }
    }
}
impl Window {
    fn rank(&mut self, m: &Matrix, j: usize, k: usize) -> Result<()> {
        if self.rank != Some((j, k)) {
            self.rank = None;
            self.previous = None;
            self.x.zeroize();
            self.out.zeroize();
            self.x.resize(m.width, 0);
            self.out.resize(4 * m.rows, 0);
            self.file.seek(SeekFrom::Start(m.input + (k * m.width) as u64))?;
            self.file.read_exact(&mut self.x)?;
            self.file.seek(SeekFrom::Start(m.product + (4 * k * m.rows) as u64))?;
            self.file.read_exact(&mut self.out)?;
            let squares = self
                .x
                .iter()
                .map(|&b| (b as i32 - 128).pow(2) as usize)
                .sum::<usize>();
            self.rms = (squares / m.width).min(255) as u8;
            self.max = *self.x.iter().max().ok_or("zero projection width")?;
            self.prefixes.zeroize();
            self.rank = Some((j, k));
        }
        Ok(())
    }
    fn emit(&mut self, matrices: &[Matrix], index: usize, r: &mut Row) -> Result<()> {
        let j = matrices.partition_point(|m| m.end <= index);
        let m = &matrices[j];
        let i = index - if j == 0 { 0 } else { matrices[j - 1].end };
        let parts = m.width / WIDTH;
        let rank = i / parts / m.rows;
        let row = i / parts % m.rows;
        let offset = i % parts * WIDTH;
        self.rank(m, j, rank)?;
        let expert = m.ids[rank];
        let start = (expert as usize * m.rows + row) * m.width / 2;
        let page = start / PAGE;
        if self.page != Some((j, page)) {
            self.page = None;
            self.previous = None;
            self.weights.resize(PAGE, 0);
            let mut file = &m.weights;
            file.seek(SeekFrom::Start((page * PAGE) as u64))?;
            file.read_exact(&mut self.weights)?;
            if let Some(pages) = &m.authenticated_pages {
                if pages[page] != Some(blake3::hash(&self.weights)) {
                    return Err("expert page changed during replay".into());
                }
            }
            self.prefixes.zeroize();
            self.page = Some((j, page));
        }
        // Compute all WIDTH-element dot products in this page together.
        // Weight block b pairs with activation block b % parts. Keep
        // intermediate sums, even though the final value is recorded.
        if let Some(kernel) = &self.kernel {
            if self.prefixes.is_empty() {
                let products = Zeroizing::new(kernel(&self.weights, &self.x, WIDTH)?);
                let blocks = PAGE * 2 / WIDTH;
                if products.len() != blocks * parts {
                    return Err("invalid expert result length".into());
                }
                let mut sum = 0i32;
                for block in 0..blocks {
                    if block % parts == 0 {
                        sum = 0;
                    }
                    sum = sum
                        .checked_add(products[block * parts + block % parts])
                        .ok_or("expert overflow")?;
                    self.prefixes.push(sum);
                }
            }
        }
        let data = &self.weights[start % PAGE..start % PAGE + m.width / 2];
        let x = &self.x[offset..offset + WIDTH];
        let weights = &data[offset / 2..offset / 2 + WIDTH / 2];
        let block = (start % PAGE * 2 + offset) / WIDTH;
        let before = if offset == 0 {
            0
        } else if self.kernel.is_some() {
            self.prefixes[block - 1]
        } else if let Some((_, sum)) = self.previous.filter(|(prev, _)| *prev + 1 == index) {
            sum
        } else {
            dot(data, &self.x[..offset])
        };
        let after = if self.kernel.is_some() {
            self.prefixes[block]
        } else {
            before + dot(weights, x)
        };
        if offset + WIDTH == m.width && after.to_le_bytes() != self.out[row * 4..row * 4 + 4] {
            return Err("expert product disagrees with Q4ROWS01".into());
        }
        self.previous = Some((index, after));
        put_dot(r, weights, x, before, after);
        // Reset at each output channel. Only intermediate accumulators
        // cross a row boundary. The channel result stays in the matrix.
        r.put((offset == 0) as u64, 1);
        r.put((offset + WIDTH != m.width) as u64, 1);
        Ok(())
    }
}

fn routes(file: &mut File, router: &layout::Router, tokens: usize) -> Result<Vec<u8>> {
    let ids = read(&mut *file, router.ranks, tokens * 8)?;
    let raw = read(file, router.probabilities, tokens * 256 * 4)?;
    for (ranks, probs) in ids.chunks_exact(8).zip(raw.chunks_exact(1024)) {
        router::Decision::parse(probs, ranks)?;
    }
    Ok(ids)
}

fn contractions(
    w: &mut Witness,
    matrices: Arc<Vec<Matrix>>,
    window: Arc<Mutex<Window>>,
    end: usize,
) {
    let bits = end.next_power_of_two().ilog2() as u8;
    let mut t = dot_table();
    let flags = t.num_wires;
    for j in 0..2 + 2 * u32::from(bits) {
        t.forward_schedule.push(BitSliceOp::Hint {
            dst: flags + j,
            hint_idx: t.num_hints,
        });
        t.num_wires += 1;
        t.num_hints += 1;
    }
    let cycle = pointer(&mut t, flags + 2, bits);
    let mut last = vec![];
    for j in 0..32 {
        t.constraints
            .push(SparseRow::product(vec![], flags, END + j));
        let dst = t.num_wires;
        t.num_wires += 1;
        t.forward_schedule.push(BitSliceOp::And {
            dst,
            a: flags + 1,
            b: END + 32 + j,
        });
        t.constraints
            .push(SparseRow::product(vec![(dst, 1)], flags + 1, END + 32 + j));
        last.push(dst);
    }
    // A single 64-token trace exceeds the signed B4 fold limit. Group
    // complete layers under that limit, keeping one global Hotwire cycle.
    // Reserve a wire for the private transcript salt.
    let pack = spliff_core::b4::layout(t.num_wires as usize + 1).unwrap().0;
    let limit = (i32::MAX as usize / 127) * pack;
    let mut regions = vec![];
    let mut start = 0;
    while start < end {
        let stop = if end - start <= limit {
            end
        } else {
            matrices
                .chunks_exact(2)
                .map(|pair| pair[1].end)
                .take_while(|&v| v <= start + limit)
                .last()
                .expect("one layer fits a signed fold")
        };
        assert!(stop > start);
        let window = window.clone();
        let matrices = matrices.clone();
        let mut spec = t.clone();
        if end > limit {
            spec.name.push_str(&format!("_{}", regions.len()));
        }
        let width = spec.num_hints as usize;
        let id = w.packed(spec, stop - start, move |out| {
            out.row_tiles(
                width,
                || window.lock().unwrap(),
                |buf, i, r| {
                    buf.emit(&matrices, start + i, r)
                        .expect("Qwen private files changed during streaming");
                    r.pointer((start + i) as u64, bits);
                },
            );
        });
        regions.push((id, cycle.clone(), (END..END + 32).collect(), last.clone()));
        start = stop;
    }
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions,
        bindings: Default::default(),
        virtual_reads: vec![],
    });
}

fn lookups(w: &mut Witness, matrices: Arc<Vec<Matrix>>, window: Arc<Mutex<Window>>, ranks: usize) {
    // Quantized input byte x+128, inverse RMS in Q10 indexed by a
    // saturated integer mean-square bin, exp indexed by x-max(x)+255.
    let spec = router::activation_spec();
    let width = spec.num_hints as usize;
    w.packed(spec, LAYERS * ranks * 2560, move |out| {
        out.row_tiles(
            width,
            || window.lock().unwrap(),
            |buf, i, r| {
                let layer = i / (ranks * 2560);
                let x = i % (ranks * 2560);
                let j = 2 * layer + usize::from(x >= ranks * 2048);
                let m = &matrices[j];
                let offset = if j.is_multiple_of(2) {
                    x
                } else {
                    x - ranks * 2048
                };
                let k = offset / m.width;
                buf.rank(m, j, k)
                    .expect("Qwen private files changed during streaming");
                let b = buf.x[offset % m.width];
                let (rms, max) = (buf.rms, buf.max);
                router::put_activations(r, [b, rms, 255 - (max - b)]);
            },
        );
    });
}

/// All 40 layers of the routed W4A8 projections. The prefix length selects
/// positions of the recorded 64-token replay. The public packet alone cannot
/// supply weights, certify the FP32 transitions, or open the model root.
pub fn qwen_tokens(root: &Path, tokens: usize) -> Result<Witness> {
    qwen_with_kernel(root, tokens, None)
}

pub fn qwen_with_kernel(
    root: &Path,
    tokens: usize,
    kernel: Option<ExpertKernel>,
) -> Result<Witness> {
    qwen_with_router(root, tokens, kernel, RouterPrivacy::PrivateMlweOneHot)
}

/// Unbound arithmetic-only replay across all 40 layers of routed W4A8
/// projections (for throughput/trace inspection only). Its statement carries
/// no model/request/authentication claims; for cryptographically bound proofs
/// tied to `Q4PM60K1` leaves, use [`qwen4_35b`].
pub fn qwen_with_router(
    root: &Path,
    tokens: usize,
    kernel: Option<ExpertKernel>,
    privacy: RouterPrivacy,
) -> Result<Witness> {
    qwen_replay(root, tokens, kernel, privacy, None)
}

/// Require a supplied `Q4INDEX1` catalog for host-side page validation during
/// local trace inspection. Does not emit an unverified `authenticated` flag in
/// the `.srel` statement; for bound model proofs, use [`qwen4_35b`].
pub fn qwen_with_catalog(
    root: &Path,
    tokens: usize,
    kernel: Option<ExpertKernel>,
    privacy: RouterPrivacy,
    index: &[u8],
) -> Result<Witness> {
    qwen_replay(root, tokens, kernel, privacy, Some(index))
}

fn qwen_replay(
    root: &Path,
    tokens: usize,
    kernel: Option<ExpertKernel>,
    privacy: RouterPrivacy,
    index: Option<&[u8]>,
) -> Result<Witness> {
    if !(16..=64).contains(&tokens) {
        return Err("Qwen prefix must have 16..=64 positions".into());
    }
    packet()?;
    let path = if root.join("trace/projections").is_file() {
        root.join("trace/projections")
    } else {
        root.join("projections")
    };
    let mut file = File::open(&path).map_err(|e| {
        format!(
            "need private Q4ROWS01 trace {} and weights/: {e}",
            path.display()
        )
    })?;
    let g = layout::geometry(&layout::layout());
    if file.metadata()?.len() != g.projection_bytes {
        return Err("wrong Q4ROWS01 length".into());
    }
    for (offset, header) in &g.trace.headers {
        if &read(&mut file, *offset, header.len())? != header {
            return Err("Q4ROWS01 header".into());
        }
    }
    let ids: Vec<_> = g
        .trace
        .routers
        .iter()
        .map(|router| routes(&mut file, router, tokens).map(Arc::new))
        .collect::<Result<_>>()?;
    if ids.len() != LAYERS {
        return Err("wrong router count".into());
    }
    let optional = |name: &str| -> Result<Option<Vec<u8>>> {
        match std::fs::read(root.join(name)) {
            Ok(data) => Ok(Some(data)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let seed = if privacy == RouterPrivacy::PrivateMlweOneHot {
        let mut key = Zeroizing::new([0u8; 32]);
        match optional("router.seed")?.map(Zeroizing::new) {
            Some(bytes) if bytes.len() == 32 => key.copy_from_slice(&bytes),
            Some(_) => return Err("expected 32-byte router seed".into()),
            None => {
                getrandom::fill(&mut key[..]).map_err(|_| "router entropy")?;
            }
        }
        Some(key)
    } else {
        None
    };
    let local_index = if index.is_none() {
        optional("index")?
    } else {
        None
    };
    let catalog = index
        .or(local_index.as_deref())
        .map(router::catalog)
        .transpose()?;
    let mut matrices = vec![];
    let mut end = 0;
    for (j, m) in g
        .trace
        .projections
        .iter()
        .filter(|m| m.experts as usize == EXPERTS)
        .enumerate()
    {
        let (width, rows) = (m.width as usize, m.rows as usize);
        let weights = File::open(root.join("weights").join(&m.name))?;
        if weights.metadata()?.len() != (EXPERTS * rows * width / 2) as u64 {
            return Err(format!("incorrect tensor length {}", m.name).into());
        }
        let route = ids.get(j / 2).ok_or("unexpected expert layer")?;
        let authenticated_pages = catalog
            .as_ref()
            .map(|c| {
                router::authenticate_pages(
                    &weights,
                    rows * width / 2,
                    route,
                    c.get(&m.name).ok_or("missing PM60 expert record")?,
                )
            })
            .transpose()?;
        end += tokens * SLOTS * rows * (width / WIDTH);
        matrices.push(Matrix {
            weights,
            authenticated_pages,
            ids: route.clone(),
            input: m.inputs,
            product: m.products,
            width,
            rows,
            end,
        });
    }
    if matrices.len() != 2 * LAYERS {
        return Err("wrong checkpoint shape".into());
    }
    let mut w = router::witness(&ids, tokens, privacy)?;
    let matrices = Arc::new(matrices);
    let window = Arc::new(Mutex::new(Window {
        file,
        rank: None,
        rms: 0,
        max: 0,
        x: vec![],
        out: vec![],
        page: None,
        weights: vec![],
        kernel,
        prefixes: vec![],
        previous: None,
    }));
    contractions(&mut w, matrices.clone(), window.clone(), end);
    lookups(&mut w, matrices, window, tokens * SLOTS);
    if let Some(key) = seed {
        router::salt_transcripts(&mut w, &key);
    }
    Ok(w)
}
pub fn qwen(root: &Path) -> Result<Witness> {
    qwen_tokens(root, 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routed() -> Result<()> {
        let t = dot_table();
        assert_eq!(t.num_wires, 22_594);
        assert_eq!(t.constraints.len(), 16_385);
        assert_eq!(t.constraints.last().unwrap().coefficients().len(), 16_448);
        for (x, weights) in [
            ([0; WIDTH], [0x88; WIDTH / 2]),
            ([255; WIDTH], [0x87; WIDTH / 2]),
            ([91; WIDTH], [0xf2; WIDTH / 2]),
        ] {
            let before = -10;
            let after = before + dot(&weights, &x);
            let mut h = vec![0; t.num_hints as usize];
            Inputs {
                rows: 1,
                width: h.len(),
                write: |_, r: &mut Row| put_dot(r, &weights, &x, before, after),
            }
            .fill_batch(0, 1, &mut [], &mut h);
            let mut bits: Vec<_> = h.iter().map(|&x| x != 0).collect();
            assert!(t.check_forward_satisfies_matrix(&[], &bits));
            for b in 0..64 {
                let index = END as usize - 2 + b;
                bits[index] ^= true;
                assert!(!t.check_forward_satisfies_matrix(&[], &bits));
                bits[index] ^= true;
            }
        }
        assert_eq!(dot(&[0x88; WIDTH / 2], &[0; WIDTH]), 524288);
        let p = packet()?;
        assert_eq!(
            (p.prompt.len(), p.generated.len(), p.generated[0]),
            (48, 16, 561)
        );
        assert_eq!(layout::geometry(&layout::layout()).trace.routers.len(), 40);
        assert!(qwen_tokens(Path::new("."), 15).is_err());
        Ok(())
    }

    #[test]
    fn paged_contractions() -> Result<()> {
        // A small private projection with its last two dot products on
        // opposite sides of a page boundary. Offset-binary 129 means +1.
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("spliff-w4a8-{}.bin", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        let weights = File::open(&path)?;
        std::fs::remove_file(&path)?;
        file.write_all(&[0x11; 131072])?;
        file.write_all(&[129; 2048])?;
        for _ in 0..128 {
            file.write_all(&2048i32.to_le_bytes())?;
        }
        let matrices = Arc::new(vec![Matrix {
            weights,
            authenticated_pages: None,
            ids: Arc::new(vec![0]),
            input: 131072,
            product: 133120,
            width: 2048,
            rows: 128,
            end: 512,
        }]);
        let buf = Window {
            file,
            rank: None,
            rms: 0,
            max: 0,
            x: vec![],
            out: vec![],
            page: None,
            weights: vec![],
            kernel: Some(Box::new(|weights, x, width| {
                Ok(weights
                    .chunks_exact(width / 2)
                    .flat_map(|w| x.chunks_exact(width).map(move |v| dot(w, v)))
                    .collect())
            })),
            prefixes: vec![],
            previous: None,
        };
        let mut w = Witness::new("paged-test", &[]);
        contractions(&mut w, matrices, Arc::new(Mutex::new(buf)), 512);
        let t = &w.srel.tables[0];
        let mut h = vec![0; t.num_hints as usize];
        let mut batch = vec![!0; 2 * h.len()];
        w.streams()[0].fill_batch(239, 33, &mut [], &mut batch);
        for i in 0..33 {
            w.streams()[0].fill_batch(239 + i, 1, &mut [], &mut h);
            for (pair, &bit) in batch.chunks_exact(2).zip(&h) {
                assert_eq!((pair[i as usize / 32] >> (i % 32)) & 1, bit);
            }
        }
        for i in [255, 256, 511, 0, 255] {
            w.streams()[0].fill_batch(i, 1, &mut [], &mut h);
            assert!(t.check_forward_satisfies_matrix(
                &[],
                &h.iter().map(|&b| b == 1).collect::<Vec<_>>()
            ));
        }
        Ok(())
    }

    #[test]
    fn unbound_replay_never_emits_authenticated_statement_and_bound_leaf_rejects_zero_weights()
    -> Result<()> {
        use spliff_core::srel::{Port, WireLink};
        use spliff_prover::folded::prove_folded_standalone;
        use spliff_verify::VerifierKey;

        // Unbound replay carries its own tag and omits checkpoint metadata.
        let ids: Vec<_> = (0..LAYERS)
            .map(|_| Arc::new([0, 1, 2, 3, 4, 5, 6, 7].repeat(16)))
            .collect();
        let w_priv = router::witness(&ids, 16, RouterPrivacy::PrivateMlweOneHot)?;
        assert_eq!(w_priv.srel.name, "qwen4-35b-a3b/unbound-replay-private");
        assert!(w_priv
            .statement
            .windows(router::UNBOUND_REPLAY_TAG.len())
            .any(|win| win == router::UNBOUND_REPLAY_TAG));
        assert!(!w_priv
            .statement
            .windows(MODEL.len())
            .any(|win| win == MODEL));
        assert!(!w_priv
            .statement
            .windows(REQUEST.len())
            .any(|win| win == REQUEST));

        // Zero weights satisfy the local dot equation but disagree with the pinned block.
        let honest_weights = [0x11u8; WIDTH / 2]; // +1 in every signed 4-bit nibble
        let x = [129u8; WIDTH]; // offset-binary +1
        let honest_after = dot(&honest_weights, &x);
        assert_eq!(honest_after, WIDTH as i32);

        let build_bound = |weights: [u8; WIDTH / 2], after: i32| {
            let mut w = Witness::new("bound-w4a8-dot", &[]);
            let mut t = dot_table();
            // Pin the first 64 bits of weight bytes (committed model leaf digest / tensor block)
            // directly onto the dot row's weight wires (`wire 2..66`) as in `qwen4_35b`.
            let expected_lo = u64::from_le_bytes(honest_weights[..8].try_into().unwrap());
            let id = w.table(t.clone(), 1, move |_, r| put_dot(r, &weights, &x, 0, after));
            // Single-row Hotwire region so `WireLink::Pin` binds the weight block in-circuit.
            t.onehot_chunks.push(OneHotChunkSpec {
                base_wire: 1,
                log_width: 0,
            });
            w.srel.tables[id as usize] = t;
            w.srel.hotwire = Some(HotwireLinkSpec {
                regions: vec![(
                    id,
                    vec![OneHotChunkSpec {
                        base_wire: 1,
                        log_width: 0,
                    }],
                    vec![],
                    vec![],
                )],
                virtual_reads: vec![],
                bindings: vec![WireLink::Pin(Port(id, 0, 2), 64, expected_lo)],
            });
            w
        };

        let honest = build_bound(honest_weights, honest_after);
        let vk = VerifierKey::from_srel(honest.srel.clone());
        let proof = prove_folded_standalone(
            &vk,
            &honest.statement,
            &honest.streams(),
            spliff_core::TerminalProfile::ZeroAbortZk,
        )
        .expect("honest bound dot proof must succeed");
        assert!(vk.verify(&honest.statement, &proof));

        // Zero-weight forgery: satisfies `int4_int8_dot512` locally (`0 + <0, x> = 0`),
        // MUST be rejected because `WireLink::Pin` binds the committed model weight block!
        let forged = build_bound([0u8; WIDTH / 2], 0);
        assert_eq!(forged.srel.vk_digest(), honest.srel.vk_digest());
        assert!(
            prove_folded_standalone(
                &vk,
                &forged.statement,
                &forged.streams(),
                spliff_core::TerminalProfile::ZeroAbortZk,
            )
            .is_err(),
            "all-zero weight forgery MUST be rejected by bound weight relation"
        );
        Ok(())
    }
}
