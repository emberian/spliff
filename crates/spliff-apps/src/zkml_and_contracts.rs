//! Routed Q4TEXT02 integer projections and small contract witnesses.
use super::*;
use spliff_core::{field::signed60, HotwireLinkSpec, PrivacyMode, Slot8, P60};
use std::sync::Arc;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Mutex,
};

mod attention;
pub mod authentic_transformer;
pub use authentic_transformer::committed_transformer;
pub use attention::{attention_gram, attention_with_query};
mod contracts;
mod dag;
pub mod delegation;
pub mod masks;
mod optimization;
mod router;
mod shielded;
pub use contracts::{contract, threshold_delegation, transfers, Asset, Transfer};
pub use delegation::{CustodianShare, Custody, DelegationKey, ShareImage, Threshold};
pub use masks::{m_mask, MaskRing, MaskWidth};
pub use router::RouterPrivacy;
use router::{EXPERTS, LAYERS, SLOTS};
pub use shielded::{shielded_transfers, shielded_transfers_with_paths, Note, ShieldedTransfer};
pub const QWEN_PRIVACY: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;

#[allow(dead_code)]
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
        // The largest term is a quotient bit with weight 2^38. SREL
        // permits shifts through 34 and an additional signed byte.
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
const CARRY: u32 = 13;
const END: u32 = 2 + 12 * WIDTH as u32;
const HINTS: u32 = END - 2 + 64 + 31 * CARRY;

fn carry(terms: &mut Vec<(u32, i8)>, j: u32, scale: i32) {
    for i in 0..CARRY {
        let sign = if i == CARRY - 1 { -1 } else { 1 };
        weighted(terms, END + 64 + j * CARRY + i, sign * scale * (1 << i));
    }
}
fn dot_table() -> TableSpec {
    let mut t = table("int4_int8_dot512", HINTS);
    let mut terms: [Vec<(u32, i8)>; 32] = std::array::from_fn(|_| vec![]);
    for i in 0..WIDTH as u32 {
        for a in 0..4 {
            for b in 0..8 {
                let u = 2 + i * 12 + a;
                let v = 2 + i * 12 + 4 + b;
                let dst = t.num_wires;
                t.num_wires += 1;
                t.forward_schedule.push(BitSliceOp::And { dst, a: u, b: v });
                t.constraints.push(SparseRow::product(vec![(dst, 1)], u, v));
                terms[(a + b) as usize].push((dst, if (a == 3) ^ (b == 7) { -1 } else { 1 }));
            }
        }
    }
    for (j, mut eq) in terms.into_iter().enumerate() {
        let i = j as u32;
        let sign = if i == 31 { -1 } else { 1 };
        eq.extend([(END + i, sign), (END + 32 + i, -sign)]);
        if i != 0 {
            carry(&mut eq, i - 1, 1);
        }
        if i != 31 {
            carry(&mut eq, i, -2);
        }
        linear(&mut t, eq);
    }
    t
}

// Eight stripes of signed W4A8 products, summed in Slot8. The width is
// at most 2048, so centered lifting agrees with the i32 dot product.
fn dot(weights: &[u8], x: &[u8]) -> i32 {
    let mut sums = Slot8::ZERO;
    for (bytes, packed) in x.chunks(64).zip(weights.chunks(32)) {
        let mut lanes = [0i32; 8];
        for (i, &a) in bytes.iter().enumerate() {
            let b = packed[i / 2] >> (4 * (i % 2));
            let k = (b << 4) as i8 >> 4;
            lanes[i % 8] += i32::from(k) * (i32::from(a) - 128);
        }
        sums = sums.add(Slot8(lanes.map(|s| signed60(s.into()))));
    }
    sums.0
        .into_iter()
        .map(|v| {
            if v > P60 / 2 {
                (v as i64 - P60 as i64) as i32
            } else {
                v as i32
            }
        })
        .sum()
}

fn put_dot(r: &mut Row, weights: &[u8], x: &[u8], before: i32, after: i32) {
    let mut columns = [0i32; 32];
    for (i, &value) in x.iter().enumerate() {
        let k = (weights[i / 2] >> (4 * (i % 2))) & 15;
        let value = value ^ 128;
        r.put(k.into(), 4);
        r.put(value.into(), 8);
        for a in 0..4 {
            for b in 0..8 {
                let bit = i32::from((k >> a) & (value >> b) & 1);
                columns[a + b] += if (a == 3) ^ (b == 7) { -bit } else { bit };
            }
        }
    }
    r.put(before as u32 as u64, 32);
    r.put(after as u32 as u64, 32);
    let mut c = 0;
    for (i, col) in columns[..31].iter().enumerate() {
        c = (c + col + ((before >> i) & 1) - ((after >> i) & 1)) >> 1;
        r.put((c as u64) & ((1 << CARRY) - 1), CARRY as usize);
    }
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
}
impl Window {
    fn rank(&mut self, m: &Matrix, j: usize, k: usize) -> Result<()> {
        if self.rank != Some((j, k)) {
            self.x = read(&mut self.file, m.input + (k * m.width) as u64, m.width)?;
            self.out = read(
                &mut self.file,
                m.product + (4 * k * m.rows) as u64,
                4 * m.rows,
            )?;
            let squares = self
                .x
                .iter()
                .map(|&b| (b as i32 - 128).pow(2) as usize)
                .sum::<usize>();
            self.rms = (squares / m.width).min(255) as u8;
            self.max = *self.x.iter().max().ok_or("zero projection width")?;
            self.prefixes.clear();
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
            let data = read(&m.weights, (page * PAGE) as u64, PAGE)?;
            if let Some(pages) = &m.authenticated_pages {
                if pages[page] != Some(blake3::hash(&data)) {
                    return Err("expert page changed during replay".into());
                }
            }
            self.weights = data;
            self.prefixes.clear();
            self.page = Some((j, page));
        }
        // Compute all WIDTH-element dot products in this page together.
        // Weight block b pairs with activation block b % parts. Keep
        // intermediate carries, even though the final value is recorded.
        if let Some(kernel) = &self.kernel {
            if self.prefixes.is_empty() {
                let products = kernel(&self.weights, &self.x, WIDTH)?;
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
        let before = if self.kernel.is_none() {
            dot(data, &self.x[..offset])
        } else if offset == 0 {
            0
        } else {
            self.prefixes[block - 1]
        };
        let after = if offset + WIDTH == m.width {
            let captured = i32::from_le_bytes(self.out[row * 4..row * 4 + 4].try_into()?);
            let computed = if self.kernel.is_some() {
                self.prefixes[block]
            } else {
                before + dot(weights, x)
            };
            if computed != captured {
                return Err("expert product disagrees with Q4ROWS01".into());
            }
            captured
        } else if self.kernel.is_some() {
            self.prefixes[block]
        } else {
            before + dot(weights, x)
        };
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
        // For canonical non-negative binary32 words unsigned ordering is
        // exact. Stable sorting preserves the lower-ID tie break.
        let scores: [u32; 256] = std::array::from_fn(|i| {
            u32::from_le_bytes(probs[i * 4..i * 4 + 4].try_into().unwrap())
        });
        if scores.iter().any(|&x| x > 0x3f800000) {
            return Err("invalid router probability".into());
        }
        let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
        order.sort_by_key(|&i| std::cmp::Reverse(scores[i as usize]));
        if &order[..8] != ranks {
            return Err("router ranks disagree with stable top eight".into());
        }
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
        let id = w.table(spec, stop - start, move |i, r| {
            window
                .lock()
                .unwrap()
                .emit(&matrices, start + i, r)
                .expect("Qwen private files changed during streaming");
            r.pointer((start + i) as u64, bits);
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
    w.table(
        router::activation_spec(),
        LAYERS * ranks * (2048 + 512),
        move |i, r| {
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
            let mut buf = window.lock().unwrap();
            buf.rank(m, j, k)
                .expect("Qwen private files changed during streaming");
            let b = buf.x[offset % m.width];
            let (rms, max) = (buf.rms, buf.max);
            router::put_activations(r, [b, rms, 255 - (max - b)]);
        },
    );
}

/// Omit the checkpoint for the bundled integer packet. An explicit path
/// always requests the private trace, even if a file is missing.
pub fn qwen_workload(
    root: Option<&Path>,
    tokens: usize,
    kernel: Option<ExpertKernel>,
) -> Result<Witness> {
    match root {
        Some(root) => qwen_with_kernel(root, tokens, kernel),
        None => attention_gram(tokens),
    }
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

/// Private replay can supply a secret, uniformly random 32-byte
/// `router.seed` file. Without it a fresh commitment is made on each
/// invocation. The native setup's optional `index` file authenticates
/// every consumed weight page. Its presence is bound in the statement.
/// File offsets and timings can disclose the schedule to the replay host.
pub fn qwen_with_router(
    root: &Path,
    tokens: usize,
    kernel: Option<ExpertKernel>,
    privacy: RouterPrivacy,
) -> Result<Witness> {
    qwen_replay(root, tokens, kernel, privacy, None)
}

/// Require a supplied Q4INDEX1 catalog. Reject missing or mismatched
/// records instead of accepting an arithmetic-only legacy trace.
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
        Some(match optional("router.seed")? {
            Some(bytes) => bytes
                .try_into()
                .map_err(|_| "expected 32-byte router seed")?,
            None => {
                let mut fresh = [0; 32];
                getrandom::fill(&mut fresh).map_err(|_| "router entropy")?;
                fresh
            }
        })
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
    let mut w = router::witness(&ids, tokens, privacy, seed, catalog.is_some())?;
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
            bits[END as usize + 30] ^= true;
            assert!(!t.check_forward_satisfies_matrix(&[], &bits));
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
        };
        let mut w = Witness::new("paged-test", &[]);
        contractions(&mut w, matrices, Arc::new(Mutex::new(buf)), 512);
        let t = &w.srel.tables[0];
        let mut h = vec![0; t.num_hints as usize];
        for i in [255, 256, 511, 0, 255] {
            w.streams()[0].fill_batch(i, 1, &mut [], &mut h);
            assert!(t.check_forward_satisfies_matrix(
                &[],
                &h.iter().map(|&b| b == 1).collect::<Vec<_>>()
            ));
        }
        Ok(())
    }
}
