//! Hiding radix-four commitments with a two-plane LogUp leaf. The only public block evaluations
//! are the padded partials of the final column fold.
use super::*;
use crate::folded::routes::Routes;
use crate::{folded::Weight, range, ProveError};
use spliff_core::TerminalProfile;
use spliff_verify::{
    hiding::masks::{Masker, PadCodec},
    links::protocol::Session,
    pcs::layers::*,
    pcs::E4Cursor,
    range::Vanish,
};
use zeroize::Zeroizing;

type Ring = [i32; PM60_D];
type Result<T> = std::result::Result<T, ProveError>;

/// The masked claim follows the wire, the caller keeps the true claim
/// for checking its products. Only the former enters the next reduction.
pub(crate) struct LinearMask<'a> {
    pads: &'a [E4],
    masker: Masker,
    pub claim: &'a mut E4,
}
impl<'a> LinearMask<'a> {
    pub fn new(pads: &'a [E4], claim: &'a mut E4) -> Self {
        Self {
            pads,
            masker: Masker::default(),
            claim,
        }
    }
    pub fn round(
        &mut self,
        tr: &mut Transcript,
        sink: &mut E4Sink,
        tag: &[u8],
        truth: &mut E4,
        zero: E4,
        two: E4,
    ) -> Option<E4> {
        let (&[a, b], tail) = self.pads.split_at_checked(2)? else {
            return None;
        };
        self.pads = tail;
        let [z, t] = self.masker.send(zero, two, a, b);
        for v in [z, t] {
            tr.absorb_e4(&v);
            sink.push_e4(v);
        }
        let x = tr.draw_e4(tag);
        *self.claim = e4_sc_next(*self.claim, z, t, x);
        *truth = e4_sc_next(*truth, zero, two, x);
        self.masker.bind(x, a, b);
        Some(x)
    }
}

// Batch OS draws for complete limbs. PadCodec still rejects residues
// outside the field and asks for fresh bytes on every retry.
fn draw_pads(codec: PadCodec, data: &mut [Ring]) -> Result<()> {
    let mut bytes = Zeroizing::new([0u8; PM60_D * 4 * 8]);
    let batch = bytes.len().min(data.len() * codec.per_ring() * 4 * 8);
    let mut left = 0;
    codec
        .draw(data, &mut |dst| {
            if left < dst.len() {
                getrandom::fill(&mut bytes[..batch]).ok()?;
                left = batch;
            }
            left -= dst.len();
            dst.copy_from_slice(&bytes[left..left + dst.len()]);
            Some(())
        })
        .ok_or(ProveError::Entropy)
}

pub(crate) fn pads(n: usize) -> Result<(Zeroizing<Vec<Ring>>, Zeroizing<Vec<E4>>)> {
    let _span = spliff_verify::profile::Span::new("pads");
    let mut data = Zeroizing::new(vec![[0; 64]; PadCodec::WIDE.rings(n)]);
    draw_pads(PadCodec::WIDE, &mut data)?;
    let values = Zeroizing::new(PadCodec::WIDE.values(&data));
    Ok((data, values))
}

/// Fresh OS entropy for every blind coefficient, including statistical
/// profiles. The terminal bank packs consecutive two-bit digits into
/// bounded coefficients to fit both openings under one terminal root.
fn blind(out: &mut [Ring], profile: TerminalProfile, capacity: usize) -> Result<()> {
    let n = blind_rings(profile);
    let pack = n.div_ceil(out.len());
    if pack > capacity {
        return Err(ProveError::Layout);
    }
    let mut storage = Zeroizing::new([0u8; BLIND * 16]);
    let bytes = &mut storage[..n * 16];
    getrandom::fill(bytes).map_err(|_| ProveError::Entropy)?;
    for (j, chunk) in bytes.chunks(16 * pack).enumerate() {
        for k in 0..64 {
            let mut v = 0;
            for ring in chunk.chunks_exact(16) {
                v = 4 * v + i32::from((ring[k / 4] >> (2 * (k % 4))) & 3);
            }
            out[j][k] = v - (1 << (2 * (chunk.len() / 16) - 1));
        }
    }
    Ok(())
}

pub(crate) fn hide_tree(
    mut levels: Levels,
    key: &PcsKey,
    bank: &[Ring],
    privacy: PrivacyMode,
) -> Result<PcsTree> {
    let _span = spliff_verify::profile::Span::new("hide_tree");
    let top = levels.last_mut().ok_or(ProveError::Layout)?;
    let start = top.len() + bank.len();
    if start + TREE_BLIND > MAX_WIDTH {
        return Err(ProveError::Layout);
    }
    top.reserve(bank.len() + TREE_BLIND);
    top.extend_from_slice(bank);
    top.resize(start + TREE_BLIND, [0; 64]);
    PadCodec::WIDE
        .blind(&mut top[start..], &mut |dst| getrandom::fill(dst).ok())
        .ok_or(ProveError::Entropy)?;
    Ok(PcsTree::finish(key, levels, privacy))
}

fn digits(x: i32, narrow: bool) -> Option<[i8; 8]> {
    let bias = if narrow { 16384 } else { 32768 };
    if !(-bias..bias).contains(&x) {
        return None;
    }
    Some(core::array::from_fn(|i| {
        let d = (((x + bias) >> (2 * i)) & 3) as i8;
        if i == 7 && narrow {
            d
        } else {
            d - 2
        }
    }))
}

/// Count 64 coefficients at once, visiting every bin even when its mask
/// is empty. Each low digit selects one intersection of two six-bit masks.
fn dense_leaf_histogram(pairs: &[[i32; 2]], bins: usize) -> Result<Zeroizing<Vec<i32>>> {
    const _: () = assert!(logup::RADIX == 64 * 64);

    // After bit k, mask j holds all lanes whose low k+1 bits equal j.
    fn decode(planes: &[u64], masks: &mut [u64; 64]) {
        masks[0] = u64::MAX;
        for (k, &plane) in planes.iter().enumerate() {
            let (lo, hi) = masks.split_at_mut(1 << k);
            for (a, b) in lo.iter_mut().zip(hi) {
                *b = *a & plane;
                *a &= !plane;
            }
        }
    }

    let (rings, tail) = pairs.as_chunks::<64>();
    if !tail.is_empty() {
        return Err(ProveError::Layout);
    }
    let high_bins = bins - logup::RADIX; // 8 or 16
    let high_bias = (high_bins / 2) as i32;
    rings
        .par_chunks(32)
        .map(|chunk| {
            let mut hist = Zeroizing::new(vec![0i32; bins]);
            let (low, high) = hist.split_at_mut(logup::RADIX);
            let mut planes = Zeroizing::new([0u64; 64]);
            let mut a = Zeroizing::new([0u64; 64]);
            let mut b = Zeroizing::new([0u64; 64]);
            for ring in chunk {
                for (word, &[lo, hi]) in planes.iter_mut().zip(ring) {
                    *word = (lo + 2048) as u64 | (((hi + high_bias) as u64) << 12);
                }
                crate::binary::transpose(&mut planes);
                decode(&planes[..6], &mut a);
                decode(&planes[6..12], &mut b);
                for (row, &upper) in low.chunks_exact_mut(64).zip(b.iter()) {
                    for (count, &lower) in row.iter_mut().zip(a.iter()) {
                        *count += (upper & lower).count_ones() as i32;
                    }
                }
                decode(&planes[12..12 + high_bins.ilog2() as usize], &mut a);
                for (count, &mask) in high.iter_mut().zip(a.iter()) {
                    *count += mask.count_ones() as i32;
                }
            }
            hist
        })
        .reduce_with(|mut a, b| {
            for (dst, &count) in a.iter_mut().zip(b.iter()) {
                *dst += count;
            }
            a
        })
        .ok_or(ProveError::Layout)
}

/// Two adjacent digits per coefficient, low first.
fn leaf_vector(
    layout: logup::Layout,
    narrow: bool,
    read: &RingReader<'_>,
    privacy: PrivacyMode,
) -> Result<Zeroizing<Vec<Ring>>> {
    let mut out = Zeroizing::new(vec![[0; PM60_D]; layout.rings()]);
    let (digits, rest) = out.split_at_mut(layout.digits);
    let (counts, pads) = rest.split_at_mut(layout.counts);
    let bias = if narrow { 16384 } else { 32768 };
    for (i, rows) in digits.chunks_exact_mut(2).enumerate() {
        let ring = checked_ring(read(i), bias).ok_or(ProveError::InvalidRow)?;
        for (dst, x) in rows.as_flattened_mut().chunks_exact_mut(2).zip(ring) {
            dst[0] = (i32::from(x) & 4095) - 2048;
            dst[1] = i32::from(x) >> 12;
        }
    }
    let pairs = digits.as_flattened().as_chunks::<2>().0;
    let hist = if skips_zero_rings(privacy) {
        let mut hist = Zeroizing::new(vec![0i32; layout.bins]);
        let high_bias = (layout.bins - logup::RADIX) as i32 / 2;
        for &[lo, hi] in pairs {
            hist[(lo + 2048) as usize] += 1;
            hist[logup::RADIX + (hi + high_bias) as usize] += 1;
        }
        hist
    } else {
        dense_leaf_histogram(pairs, layout.bins)?
    };
    for (pair, &m) in counts
        .as_flattened_mut()
        .chunks_exact_mut(2)
        .zip(hist.iter())
    {
        pair[0] = ((m + 2048) & 4095) - 2048;
        pair[1] = (m + 2048) >> 12;
    }
    draw_pads(logup::CODEC, pads)?;
    Ok(out)
}

struct Columns {
    vector: Zeroizing<Vec<Ring>>,
    data: Zeroizing<Vec<Ring>>,
    partials: Zeroizing<Vec<[E4; 64]>>,
    masks: Zeroizing<Vec<Ring>>,
    low: Zeroizing<Vec<Ring>>,
}

fn image(
    key: &PcsKey,
    rows: &[Ring],
    offset: usize,
    privacy: PrivacyMode,
) -> ([u64; IMAGE_WORDS], [Ring; PCS_RANK]) {
    let input = std::iter::repeat_n([0; 64], offset).chain(rows.iter().copied());
    let full = BlockScratch::default().commit(key, input, privacy);
    let words = leaf_image(&full);
    let low = full.map(|r| r.map(|v| (v & ((1 << DROP) - 1)) as i32 - (1 << (DROP - 1))));
    (words, low)
}

impl Columns {
    fn commit(
        key: &PcsKey,
        vector: Zeroizing<Vec<Ring>>,
        bank: &[Ring],
        profile: TerminalProfile,
        privacy: PrivacyMode,
    ) -> Result<(Self, Vec<Ring60>)> {
        let n = vector.len().div_ceil(COLUMN);
        if n == 1 {
            let mut data = Zeroizing::new(vector.to_vec());
            data.resize(vector.len() + BLIND_CAP, [0; PM60_D]);
            blind(&mut data[vector.len()..], profile, BLIND_PACK)?;
            data.extend_from_slice(bank);
            let (words, lo) = image(key, &data, 0, privacy);
            let mut images = vec![[0; 64]; image_rings(1)];
            images.as_flattened_mut()[..IMAGE_WORDS].copy_from_slice(&words);
            return Ok((
                Self {
                    vector,
                    data,
                    low: Zeroizing::new(lo.to_vec()),
                    partials: Zeroizing::new(Vec::new()),
                    masks: Zeroizing::new(Vec::new()),
                },
                images,
            ));
        }
        let mut data = Zeroizing::new(vec![[0; 64]; n * MASK_START]);
        let mut partials = Zeroizing::new(vec![[E4::ZERO; 64]; n]);
        let mut low = Zeroizing::new(vec![[0; 64]; (n + 1) * PCS_RANK]);
        let mut images = vec![[0; 64]; image_rings(n + 1)];
        data.par_chunks_mut(MASK_START)
            .zip(partials.par_iter_mut())
            .zip(low.par_chunks_mut(PCS_RANK))
            .zip(images.as_flattened_mut().par_chunks_exact_mut(IMAGE_WORDS))
            .enumerate()
            .try_for_each(|(j, (((rows, q), lo), words))| {
                let src = &vector[j * COLUMN..vector.len().min((j + 1) * COLUMN)];
                rows[..src.len()].copy_from_slice(src);
                // Six balanced base-1024 digits for each limb, laid out
                // coefficient-wise so reading q commutes with the fold.
                let codec = PadCodec::PARTIAL;
                let mut packed = Zeroizing::new([[0; PM60_D]; PadCodec::PARTIAL.rings(PM60_D)]);
                draw_pads(codec, &mut packed[..])?;
                for (i, value) in q.iter_mut().enumerate() {
                    let start = i % codec.per_ring() * PARTIAL_RINGS;
                    let d = &packed[i / codec.per_ring()][start..][..PARTIAL_RINGS];
                    *value = codec.value(d);
                    for (row, &v) in rows[COLUMN..].iter_mut().zip(d) {
                        row[i] = v;
                    }
                }
                blind(&mut rows[BLIND_START..], profile, BLIND_PACK)?;
                let (w, r) = image(key, rows, 0, privacy);
                words.copy_from_slice(&w);
                lo.copy_from_slice(&r);
                Ok::<_, ProveError>(())
            })?;
        let mut masks = Zeroizing::new(vec![[0; 64]; LEAF_WIDTH - BLIND_START]);
        let (blind_rows, pads) = masks.split_at_mut(MASK_START - BLIND_START);
        pads[..bank.len()].copy_from_slice(bank);
        blind(blind_rows, profile, BLIND_PACK)?;
        let (words, lo) = image(key, &masks, BLIND_START, privacy);
        images.as_flattened_mut()[n * IMAGE_WORDS..][..IMAGE_WORDS].copy_from_slice(&words);
        low[n * PCS_RANK..].copy_from_slice(&lo);
        Ok((
            Self {
                vector,
                data,
                partials,
                masks,
                low,
            },
            images,
        ))
    }
}

// One u16 holds all eight radix-four digits, biased by two. For a
// narrow source the top digit is unsigned, so its code starts at 0x8000.
// Expand at most one key block per worker, or a bounded stripe for folding.
type Codes = [u16; PM60_D];

fn encode_ring(ring: Ring, narrow: bool) -> Codes {
    let zero = if narrow { 0xc000 } else { 0x8000 };
    ring.map(|x| (x as u16).wrapping_add(zero))
}

fn expand_codes(src: range::CodeSource<'_>, start: usize, end: usize, dst: &mut Vec<i8>) {
    let end = end.min(src.len);
    dst.resize((end - start) * PM60_D * PLANES, 0);
    for (i, ring) in (start..end).zip(dst.chunks_exact_mut(PM60_D * PLANES)) {
        for (out, code) in ring.chunks_exact_mut(PLANES).zip((src.read)(i)) {
            for (j, x) in out.iter_mut().enumerate() {
                *x = ((code >> (2 * j)) & 3) as i8 - 2;
            }
        }
    }
}

pub(crate) struct Committed<'a> {
    routes: Routes,
    pub(crate) resident: Option<Box<dyn crate::stage1::DigitsHandle + 'a>>,
    shape: Shape,
    digits: Zeroizing<Vec<i8>>,
    // Only the fresh linear pads need storage on the large host path.
    // The caller can replay the exact committed rings for each opening.
    pub(crate) replay_bank: Option<Zeroizing<Vec<Ring>>>,
    repeated: Vec<bool>,
    pub linear: Zeroizing<Vec<E4>>,
    masks: Zeroizing<Vec<E4>>,
    tree: Option<PcsTree>,
    columns: Option<Columns>,
    pub roots: Vec<Ring60>,
}

/// Existing byte kernels consume one physical stripe at a time. Keep
/// every key column distinct, sum in frequency space and round only once.
/// A ragged final stripe has literal zero padding, including absent stripes.
#[cfg(not(target_family = "wasm"))]
fn striped_blocks(
    key: &PcsKey,
    width: usize,
    data: &[i8],
    mut commit: impl FnMut(&[[u64; 128]], &[i8]) -> Result<Vec<crate::stage1::BlockSpectrum>>,
) -> Result<Vec<crate::stage1::BlockSpectrum>> {
    if width == PCS_BLOCK {
        return commit(key.prepared_freqs(), data);
    }
    const BYTES: usize = PCS_BLOCK * PM60_D;
    const BATCH: usize = 512;
    // Use the first live stripe to let a CPU-only engine decline before
    // allocating staging buffers or gathering the expanded key.
    let mut sums = commit(key.prepared_freqs(), &data[..BYTES])?;
    if sums.len() != 1 {
        return Err(ProveError::Layout);
    }
    let (freqs, stride) = key.freqs_for_width(width);
    let block = width * PM60_D;
    let count = data.len().div_ceil(block);
    sums.resize(count, [[0; 128]; PCS_RANK]);
    let mut stripe_key = Vec::with_capacity(PCS_BLOCK * PCS_RANK);
    let mut stripe = Zeroizing::new(vec![0i8; count.min(BATCH) * BYTES]);
    for offset in (0..width).step_by(PCS_BLOCK) {
        stripe_key.clear();
        for row in freqs.chunks_exact(stride) {
            stripe_key.extend_from_slice(&row[offset..][..PCS_BLOCK]);
        }
        let first = usize::from(offset == 0);
        let rest = &data[(first * block).min(data.len())..];
        for (batch, dst) in rest
            .chunks(BATCH * block)
            .zip(sums[first..].chunks_mut(BATCH))
        {
            let input = &mut stripe[..dst.len() * BYTES];
            for (src, chunk) in batch.chunks(block).zip(input.chunks_exact_mut(BYTES)) {
                let bytes = src.get(offset * PM60_D..).unwrap_or_default();
                let n = bytes.len().min(BYTES);
                chunk[..n].copy_from_slice(&bytes[..n]);
                chunk[n..].fill(0);
            }
            let products = commit(&stripe_key, input)?;
            if products.len() != dst.len() {
                return Err(ProveError::Layout);
            }
            for (sum, product) in dst.iter_mut().zip(products) {
                for (x, &y) in sum
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(product.as_flattened())
                {
                    *x = add60(*x, y);
                }
            }
        }
    }
    Ok(sums)
}

impl<'a> Committed<'a> {
    // W0 and each subsequent layer already have signed bytes in key order.
    // Keep the implicit bottom level and all host masking steps unchanged.
    fn digit_levels(
        key: &PcsKey,
        lay: &Layer,
        data: &[i8],
        privacy: PrivacyMode,
        repeated: &[bool],
        engine: Option<&dyn crate::FusedTableEngine>,
        resident: Option<&dyn crate::stage1::DigitsHandle>,
        routes: Routes,
    ) -> Result<Levels> {
        let len = data.len() / PM60_D;
        let higher = |next| {
            if lay.compact() {
                vec![Vec::new(), next]
            } else {
                let mut levels = PcsTree::build_levels(key, next, privacy);
                levels.insert(0, Vec::new());
                levels
            }
        };
        #[cfg(not(target_family = "wasm"))]
        if let Some(device) = engine.filter(|_| resident.is_some() || lay.r_blk >= PCS_BLOCK) {
            let blocks = match resident {
                Some(handle) => handle.indexed_blocks(key.freqs_for_width(lay.r_blk).0),
                None => striped_blocks(key, lay.r_blk, data, |matrix, stripe| {
                    device.radix4_blocks(matrix, stripe, privacy)
                })
                .map(|rows| (rows, None)),
            };
            match blocks {
                Ok((blocks, map)) => {
                    if map.map_or(blocks.len(), |ids| ids.len()) != lay.m
                        || map.is_some_and(|ids| ids.iter().any(|&i| i >= blocks.len()))
                    {
                        return Err(ProveError::Layout);
                    }
                    let path = if resident.is_some() {
                        "resident"
                    } else {
                        "stripes"
                    };
                    routes.event("pcs_blocks", path, "accepted");
                    let next = spectrum_level(blocks, map, lay.mp);
                    if let Some(handle) = resident
                        .filter(|_| !lay.compact() && block_width_for_tree(next.len()) == PCS_BLOCK)
                    {
                        match handle.upper_blocks(key.prepared_freqs(), &next) {
                            Ok(rows) => {
                                let n = next.len().div_ceil(PCS_BLOCK);
                                if rows.len() != n {
                                    return Err(ProveError::Layout);
                                }
                                routes.event("pcs_upper", "resident", "accepted");
                                let upper = spectrum_level(rows, None, n.next_power_of_two());
                                let mut levels = vec![Vec::new(), next];
                                levels.extend(PcsTree::build_levels(key, upper, privacy));
                                return Ok(levels);
                            }
                            Err(ProveError::Unsupported) => {
                                routes.event("pcs_upper", "host", "unsupported");
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    return Ok(higher(next));
                }
                Err(ProveError::Unsupported) if resident.is_none() => {}
                Err(e) => return Err(e),
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = (engine, resident);
        let reason = if engine.is_none() {
            "no_engine"
        } else if lay.r_blk < PCS_BLOCK {
            "block_width"
        } else {
            "unsupported"
        };
        routes.event("pcs_blocks", "host", reason);
        let next = commit_level(len, lay.r_blk, lay.mp, repeated, |_scratch, range| {
            let rings = &data.as_chunks::<PM60_D>().0[range];
            let trim = skips_zero_rings(privacy);
            #[cfg(not(target_family = "wasm"))]
            {
                key.commit_block_radix4(rings, trim)
            }
            #[cfg(target_family = "wasm")]
            {
                _scratch.0.clear();
                _scratch.0.extend(rings.iter().map(|r| {
                    if trim && *r == [0; PM60_D] {
                        [0; PM60_D]
                    } else {
                        ntt16::radix4_slots(r)
                    }
                }));
                commit_block(key, &_scratch.0, privacy)
            }
        });
        Ok(higher(next))
    }

    pub fn new(
        key: &PcsKey,
        shape: Shape,
        read: &RingReader<'_>,
        profile: TerminalProfile,
        privacy: PrivacyMode,
        engine: Option<&'a dyn crate::FusedTableEngine>,
        cached: Option<(
            &crate::stage1::FoldedLayout,
            Box<dyn crate::stage1::W0Contraction + 'a>,
        )>,
        routes: Routes,
    ) -> Result<Self> {
        let (bank, linear) = pads(2 * vars(shape.data))?;
        let (mask_bank, masks) = pads(shape.masks())?;
        if shape.leaf() {
            routes.event("logup_commit", "host", "leaf");
            let _span = spliff_verify::profile::Span::new("logup_commit");
            let layout = logup::Layout::new(shape);
            let vector = leaf_vector(
                layout,
                shape.narrow,
                &|i| {
                    if i < shape.data {
                        read(i)
                    } else {
                        bank[i - shape.data]
                    }
                },
                privacy,
            )?;
            let (columns, roots) = Columns::commit(key, vector, &mask_bank, profile, privacy)?;
            return Ok(Self {
                routes,
                shape,
                resident: None,
                digits: Zeroizing::new(Vec::new()),
                replay_bank: None,
                repeated: Vec::new(),
                linear,
                masks,
                tree: None,
                columns: Some(columns),
                roots,
            });
        }
        let mut timer = spliff_verify::profile::Span::new("digits");
        #[cfg(feature = "folded-profile")]
        let w0_digits = shape
            .narrow
            .then(|| spliff_verify::profile::Span::new("w0_digits"));
        let source = crate::stage1::DigitSource {
            rings: shape.size / PLANES,
            narrow: shape.narrow,
            read: &|i| {
                if i < shape.data {
                    read(i)
                } else {
                    bank.get(i - shape.data).copied().unwrap_or([0; 64])
                }
            },
        };
        let layer = Layer::new(shape);
        let stage = if shape.narrow {
            "w0_digits"
        } else {
            "pcs_digits"
        };
        let resident = match (engine, layer.as_ref()) {
            (Some(device), Some(lay)) if privacy == PrivacyMode::ZkStructuralZeroSkip => {
                let had_cache = cached.is_some();
                let retained = match cached {
                    Some((layout, cache)) => cache.encode(source, lay.r_blk, layout),
                    None => Err(ProveError::Unsupported),
                };
                let retained_ok = retained.is_ok();
                match retained.or_else(|e| match e {
                    ProveError::Unsupported => device.resident_digits(source, lay.r_blk, privacy),
                    e => Err(e),
                }) {
                    Ok(handle) => {
                        if retained_ok {
                            routes.event(stage, "resident_retained", "accepted");
                        } else {
                            let reason = if had_cache {
                                "retention_declined"
                            } else {
                                "no_cache"
                            };
                            routes.event(stage, "resident_upload", reason);
                        }
                        Some(handle)
                    }
                    Err(ProveError::Unsupported) => None,
                    Err(e) => return Err(e),
                }
            }
            _ => None,
        };
        let mut data = Zeroizing::new(Vec::new());
        // A device that can hold the digit commitment may still lack
        // workspace for the range proof. Keep a reader for that fallback
        // instead of downloading eight full digit planes.
        let can_replay =
            shape.data >= 262_144 && skips_zero_rings(privacy) && !cfg!(target_family = "wasm");
        let replay = resident.is_none() && can_replay;
        if resident.is_none() {
            let path = if replay { "host_replay" } else { "host_dense" };
            let reason = if layer.is_none() {
                "leaf"
            } else if privacy != PrivacyMode::ZkStructuralZeroSkip {
                "constant_time"
            } else if engine.is_none() {
                "no_engine"
            } else {
                "unsupported"
            };
            routes.event(stage, path, reason);
        }
        if !replay && resident.is_none() {
            data.resize(shape.size * 64, 0i8);
            data.par_chunks_mut(64 * PLANES)
                .enumerate()
                .try_for_each(|(i, chunk)| {
                    for (dst, x) in chunk.chunks_exact_mut(PLANES).zip((source.read)(i)) {
                        dst.copy_from_slice(
                            &digits(x, shape.narrow).ok_or(ProveError::InvalidRow)?,
                        );
                    }
                    Ok::<_, ProveError>(())
                })?;
        }
        #[cfg(feature = "folded-profile")]
        drop(w0_digits);
        // The encoding of zero depends on the sign plane. Only complete
        // blocks can reuse the same image and the same partial evaluation.
        let repeated = if replay {
            let width = layer.as_ref().ok_or(ProveError::Layout)?.r_blk / PLANES;
            let bias = if shape.narrow { 1 << 14 } else { 1 << 15 };
            (0..source.rings.div_ceil(width))
                .into_par_iter()
                .map(|j| {
                    let end = (j + 1) * width;
                    let mut repeated = end <= source.rings;
                    for i in j * width..end.min(source.rings) {
                        let r =
                            checked_ring((source.read)(i), bias).ok_or(ProveError::InvalidRow)?;
                        repeated &= r == [0; PM60_D];
                    }
                    Ok(repeated)
                })
                .collect::<Result<Vec<_>>>()?
        } else if let Some(lay) = layer
            .as_ref()
            .filter(|_| resident.is_none() && skips_zero_rings(privacy))
        {
            let zero = digits(0, shape.narrow).unwrap();
            data.par_chunks_exact(lay.r_blk * PM60_D)
                .map(|block| block.chunks_exact(PLANES).all(|d| d == zero))
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(feature = "folded-profile")]
        if !data.is_empty()
            && shape.narrow
            && privacy == PrivacyMode::ZkStructuralZeroSkip
            && std::env::var_os("SPLIFF_FOLDED_TIMINGS").is_some()
        {
            timer.next("census");
            let rows = &data[..shape.data * 64 * PLANES];
            let code = digits(0, true).unwrap();
            let zero = rows
                .par_chunks_exact(64 * PLANES)
                .filter(|r| r.chunks_exact(PLANES).all(|d| d == code))
                .count();
            let encoded = rows.par_chunks_exact(64).filter(|r| **r == [0; 64]).count();
            eprintln!(
                "w0 logical={} zero={zero} encoded={} encoded_zero={encoded} repeated={} digit_bytes={}",
                shape.data,
                rows.len() / 64,
                repeated.iter().filter(|&&v| v).count(),
                data.len()
            );
        }
        timer.next(if shape.narrow {
            "w0_source"
        } else {
            "next_source"
        });
        let (tree, columns, roots) = {
            let lay = layer.ok_or(ProveError::Layout)?;
            let streamed_levels = || {
                #[cfg(target_family = "wasm")]
                unreachable!();
                #[cfg(not(target_family = "wasm"))]
                {
                    let codes = range::CodeSource {
                        len: source.rings,
                        read: &|i| encode_ring((source.read)(i), shape.narrow),
                    };
                    let next =
                        commit_level(shape.size, lay.r_blk, lay.mp, &repeated, |_, range| {
                            let mut buf = Zeroizing::new(Vec::new());
                            expand_codes(codes, range.start / PLANES, range.end / PLANES, &mut buf);
                            key.commit_block_radix4(buf.as_chunks::<PM60_D>().0, true)
                        });
                    let mut levels = PcsTree::build_levels(key, next, privacy);
                    levels.insert(0, Vec::new());
                    levels
                }
            };
            let levels = if replay {
                routes.event("pcs_blocks", "host_replay", "no_resident_digits");
                streamed_levels()
            } else {
                match Self::digit_levels(
                    key,
                    &lay,
                    &data,
                    privacy,
                    &repeated,
                    engine,
                    resident.as_deref(),
                    routes,
                ) {
                    Err(ProveError::Unsupported) if can_replay => {
                        routes.event("pcs_blocks", "host_replay", "unsupported");
                        streamed_levels()
                    }
                    Err(ProveError::Unsupported) => {
                        data.resize(shape.size * 64, 0);
                        resident
                            .as_ref()
                            .ok_or(ProveError::Layout)?
                            .download(&mut data)?;
                        routes.event("pcs_blocks", "host_download", "unsupported");
                        Self::digit_levels(
                            key,
                            &lay,
                            &data,
                            privacy,
                            &repeated,
                            None,
                            None,
                            Routes::default(),
                        )?
                    }
                    other => other?,
                }
            };
            timer.next("hide_source");
            let tree = hide_tree(levels, key, &mask_bank, privacy)?;
            let roots = tree.root.to_vec();
            (Some(tree), None, roots)
        };
        Ok(Self {
            routes,
            shape,
            resident,
            digits: data,
            replay_bank: can_replay.then_some(bank),
            repeated,
            linear,
            masks,
            tree,
            columns,
            roots,
        })
    }
    #[cfg(any(
        test,
        not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "dotprod"
        ))
    ))]
    fn ring(digits: &[i8], i: usize) -> Ring {
        core::array::from_fn(|k| i32::from(digits[64 * i + k]))
    }
}

pub(crate) struct Opening {
    pub data: Zeroizing<Vec<Ring>>,
    pub leaf: Leaf,
}

// Internal blocks use two-bit digits. Leaf data and pads use at most
// 12 bits. Each packed half-sum fits i64 even at the larger width.
const _: () = assert!((MAX_WIDTH as u64) * 2048 * (1 << 30) <= i64::MAX as u64);
fn digit_partial<T: Copy + Into<i32> + Default + Eq>(
    weights: &[Weight],
    rings: &[[T; PM60_D]],
    privacy: PrivacyMode,
) -> [E4; PM60_D] {
    let mut sums = [[0i64; 8]; PM60_D];
    for (&weight, ring) in weights.iter().zip(rings) {
        if skips_zero_rings(privacy) && *ring == [T::default(); PM60_D] {
            continue;
        }
        #[cfg(test)]
        ops::add(&ops::PARTIALS, 1);
        for (acc, &v) in sums.iter_mut().zip(ring) {
            weight.add(acc, v.into());
        }
    }
    sums.map(Weight::finish)
}

// Prepare the public row once, including the choice of CPU kernel.
enum DigitWeights {
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    Split(Vec<Weight>),
    #[cfg(target_arch = "x86_64")]
    Packed(x86::Weights),
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon(neon::Weights),
}

impl DigitWeights {
    fn new(row: &[E4]) -> Self {
        #[cfg(target_arch = "x86_64")]
        if let Some(weights) = x86::Weights::new(row) {
            return Self::Packed(weights);
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            Self::Neon(neon::Weights::new(row))
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        Self::Split(row.iter().copied().map(Weight::new).collect())
    }

    fn partial(&self, rings: &[[i8; PM60_D]], privacy: PrivacyMode) -> [E4; PM60_D] {
        match self {
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            Self::Split(w) => digit_partial(w, rings, privacy),
            #[cfg(target_arch = "x86_64")]
            Self::Packed(w) => x86::digit_partial(w, rings, privacy),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Self::Neon(w) => neon::digit_partial(w, rings, privacy),
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
))]
use super::neon::fold_digits;

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_feature = "dotprod"
)))]
fn fold_digits(
    coins: &[[i8; PM60_D]],
    width: usize,
    digits: &[i8],
    _repeated: &[bool],
    privacy: PrivacyMode,
) -> Zeroizing<Vec<[i64; PM60_D]>> {
    #[cfg(target_arch = "x86_64")]
    if let Some(folded) = x86::fold_digits(coins, width, digits, _repeated, privacy) {
        return folded;
    }
    let wide: Vec<_> = coins.iter().map(|c| c.map(i32::from)).collect();
    fold_blocks(
        &wide,
        width,
        digits.len() / PM60_D,
        &|i| Committed::ring(digits, i),
        privacy,
    )
}

fn open_columns(
    mut cols: Columns,
    roots: &[Ring60],
    tr: &mut Transcript,
    sink: &mut E4Sink,
    linear: &Linear<'_>,
    masks: &[E4],
    privacy: PrivacyMode,
) -> Result<Opening> {
    let mut timer = spliff_verify::profile::Span::new("logup");
    let shape = linear.shape;
    let layout = logup::Layout::new(shape);
    let coins = logup::challenges(tr).ok_or(ProveError::Sumcheck)?;
    let pads = Zeroizing::new(logup::CODEC.values(&cols.vector[layout.digits + layout.counts..]));
    let mut tree = range::logup::Fractions::new(layout, cols.vector.as_flattened(), coins);
    let mut unused = E4Cursor::new(&[]);
    let mut session = Session::prove(&mut unused, &pads);
    let form = logup::reduce(
        tr,
        &mut session,
        Some(&mut tree),
        layout,
        coins,
        linear.target,
    )
    .ok_or(ProveError::Sumcheck)?;
    sink.extend(session.wire);
    drop(tree);
    timer.next("leaf_linear");

    let len = layout.rings().next_power_of_two() * PM60_D;
    let mut l = eq_e4(&form.point);
    l.truncate(layout.digits * PM60_D);
    let original = eq_e4(linear.point);
    l.par_chunks_exact_mut(2).enumerate().for_each(|(i, pair)| {
        let w = if i < shape.data * PM60_D {
            original[i].mul(linear.scale)
        } else {
            linear.pads.as_flattened()[i - shape.data * PM60_D]
        };
        pair[0] = pair[0].mul(form.factor).add(w);
        pair[1] = pair[1].mul(form.factor).add(w.scale(logup::RADIX as u64));
    });
    l.extend_from_slice(form.aux.as_flattened());
    l.resize(len, E4::ZERO);
    let mut w = vec![E4::ZERO; len];
    w.par_iter_mut()
        .zip(cols.vector.as_flattened())
        .for_each(|(dst, &x)| *dst = E4::from_scalar(signed60(x.into())));
    let mut claim = form.target;
    let mask = LinearMask::new(masks, &mut claim);
    let (mut r, scale) =
        inner_sumcheck(l, w, tr, sink, form.target, Some(mask)).ok_or(ProveError::Sumcheck)?;
    if scale != form.eval(linear, &r) {
        return Err(ProveError::Sumcheck);
    }
    if cols.partials.is_empty() {
        let (leaf, _) =
            finish_leaf(tr, roots, &r, claim, &[], shape, scale).ok_or(ProveError::Sumcheck)?;
        cols.data.extend_from_slice(&cols.low);
        return Ok(Opening {
            data: cols.data,
            leaf,
        });
    }
    timer.next("open_columns");
    let weights: Vec<_> = eq_e4(&r[6..COLUMN_VARS])
        .into_iter()
        .map(Weight::new)
        .collect();
    let mut z = Zeroizing::new(
        cols.data
            .par_chunks_exact(MASK_START)
            .map(|rows| digit_partial(&weights, &rows[..COLUMN], privacy))
            .collect::<Vec<_>>(),
    );
    let coeff = eq_e4(&r[..6]);
    let columns = eq_e4(&r[COLUMN_VARS..]);
    let at = |v: &[[E4; 64]]| {
        E4::sum_products(
            v.iter()
                .zip(&columns)
                .map(|(row, &e)| (spliff_verify::pcs::e4_dot(row, &coeff), e)),
        )
    };
    let (value, pad) = (at(&z), at(&cols.partials));
    // Resume the same Libra mask at the extra variable. No clear
    // evaluation or pad is sent to the verifier.
    let mut mask = LinearMask::new(masks, &mut claim);
    for &x in &r {
        mask.masker.bind(x, mask.pads[0], mask.pads[1]);
        mask.pads = &mask.pads[2..];
    }
    let zero = scale.mul(value);
    let two = E4::ZERO.sub(scale.mul(value.add(pad.add(pad))));
    let mut truth = zero;
    let x = mask
        .round(tr, sink, b"pcs/sc", &mut truth, zero, two)
        .ok_or(ProveError::Sumcheck)?;
    r.push(x);
    for (y, &q) in z
        .as_flattened_mut()
        .iter_mut()
        .zip(cols.partials.as_flattened())
    {
        *y = y.add(x.mul(q));
        sink.push_e4(*y);
    }
    let (leaf, coins) =
        finish_leaf(tr, roots, &r, claim, &z, shape, scale).ok_or(ProveError::Sumcheck)?;
    let coins: Vec<_> = coins.iter().map(|c| c.map(i32::from)).collect();
    let folded = fold_blocks(
        &coins,
        MASK_START,
        cols.data.len(),
        &|i| cols.data[i],
        privacy,
    );
    let lo = fold_blocks(
        &coins,
        PCS_RANK,
        coins.len() * PCS_RANK,
        &|i| cols.low[i],
        privacy,
    );
    let mut data = Zeroizing::new(Vec::with_capacity(LEAF_WIDTH + LEAF_LOW_RINGS));
    data.extend(folded.iter().map(|r| r.map(|v| v as i32)));
    data.resize(LEAF_WIDTH, [0; 64]);
    for (dst, &x) in data[BLIND_START..]
        .as_flattened_mut()
        .iter_mut()
        .zip(cols.masks.as_flattened())
    {
        *dst += x;
    }
    for (k, row) in lo.iter().enumerate() {
        data.push(core::array::from_fn(|i| {
            row[i] as i32 + cols.low[coins.len() * PCS_RANK + k][i]
        }));
    }
    Ok(Opening { data, leaf })
}

fn operators(key: &PcsKey, lay: &Layer, c: &[Ring], end: &Endpoint, ch: &Checks) -> Vec<LayerOp> {
    let adj = LayerAdjoint::new(&ch.u);
    let mut ops = vec![LayerOp {
        blocks: vec![(lay.w.offset, E4::ONE)],
        base: adj.key_columns(key, lay.r_blk, &ch.eta),
    }];
    let g = ch.gamma;
    let g2 = g.mul(g);
    let row = eq_e4(&end.r[6..lay.split()]);
    ops.push(LayerOp::sparse(
        row.into_iter()
            .enumerate()
            .map(|(i, w)| (lay.w.offset + i, w.mul(g)))
            .collect(),
        ch.u,
    ));
    let mut blocks = Vec::new();
    let mut entries = Vec::new();
    let cols = eq_e4(&end.r[lay.split()..]);
    for (seg, basis, scale) in [
        (lay.t[0].0, &ch.eta[..], E4::ONE),
        (lay.z[0].0, &BASIS[..], g),
    ] {
        for (k, &b) in basis.iter().enumerate() {
            for (d, power) in DIGIT_POWERS.into_iter().enumerate() {
                let start = seg.offset + (k * PCS_DIGITS + d) * lay.mp;
                blocks.push((start, E4::ZERO.sub(scale.mul(b).scale(power))));
                if seg.offset == lay.z[0].0.offset {
                    let w = g2.mul(b).scale(power);
                    entries.extend(
                        cols[..lay.m]
                            .iter()
                            .enumerate()
                            .map(|(j, &e)| (start + j, e.mul(w))),
                    );
                }
            }
        }
    }
    let base = c
        .par_iter()
        .map(|poly| adj.apply(&[ring_to_slots(poly)]))
        .collect();
    ops.push(LayerOp { base, blocks });
    ops.push(LayerOp::sparse(
        entries,
        eq_e4(&end.r[..6]).try_into().unwrap(),
    ));
    ops.push(LayerOp {
        base: PadCodec::WIDE.weight_rings(&end.terms, PadCodec::WIDE.rings(end.terms.len())),
        blocks: vec![(lay.pads, g2)],
    });
    let mut power = g2;
    for (i, levels) in [&lay.t, &lay.z].into_iter().enumerate() {
        for (j, p) in ch.trees[i].iter().enumerate() {
            power = power.mul(g);
            let (seg, len, b, mp) = levels[j];
            let next = levels.get(j + 1).map(|v| v.0);
            let rb = eq_e4(&p.r_b);
            push_tree_lhs(
                &mut ops,
                key,
                seg,
                len,
                b,
                next.is_some(),
                p.m_cur,
                &rb,
                &p.eta,
                &adj,
                power,
            );
            if let Some(next) = next {
                push_tree_rhs(&mut ops, next, p.m_cur, mp, &rb, &p.eta, &ch.u, power);
            } else {
                push_tree_ulo(
                    &mut ops,
                    RootDigits {
                        offset: lay.low[i].offset,
                        stride: 1,
                    },
                    &p.eta,
                    &ch.u,
                    power,
                );
            }
        }
    }
    ops
}

pub(crate) fn prove<'a>(
    engine: Option<&'a dyn crate::FusedTableEngine>,
    key: &PcsKey,
    tr: &mut Transcript,
    roots: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    mut current: Committed<'a>,
    first: Option<&RingReader<'_>>,
    mut point: Vec<E4>,
    mut scale: E4,
    mut claim: E4,
    profile: TerminalProfile,
    privacy: PrivacyMode,
) -> Result<Opening> {
    let mut previous: Option<Zeroizing<Vec<Ring>>> = None;
    loop {
        let shape = current.shape;
        let routes = current.routes;
        let source = current.replay_bank.as_deref();
        let read = |i: usize| {
            let ring = if i >= shape.data {
                source
                    .unwrap()
                    .get(i - shape.data)
                    .copied()
                    .unwrap_or([0; PM60_D])
            } else if let Some(data) = &previous {
                data[i]
            } else {
                first.expect("first layer reader")(i)
            };
            encode_ring(ring, shape.narrow)
        };
        let codes = source.map(|_| range::CodeSource {
            len: shape.size / PLANES,
            read: &read,
        });
        let linear = Linear::new(shape, &point, scale, claim);
        if let Some(cols) = current.columns {
            routes.event("logup_open", "host", "leaf");
            return open_columns(
                cols,
                &current.roots,
                tr,
                sink,
                &linear,
                &current.masks,
                privacy,
            );
        }
        let v = Vanish::draw(tr, vars(shape.size), shape.narrow);
        let (r, last, w) = range::prove(
            routes,
            engine.filter(|_| privacy == PrivacyMode::ZkStructuralZeroSkip),
            current.resident.as_deref(),
            privacy,
            tr,
            sink,
            &linear,
            &v,
            &current.digits,
            codes,
            &current.masks,
        )
        .ok_or(ProveError::Sumcheck)?;
        let at = v.at(&r, linear.eval(&r), w);
        let end = Endpoint::new(tr, r, last, w, at);
        let tree = current.tree.ok_or(ProveError::Layout)?;
        let lay = Layer::new(shape).ok_or(ProveError::Layout)?;
        let mut timer = spliff_verify::profile::Span::new("partials");
        let weights = eq_e4(&end.r[6..lay.split()]);
        let mut z = vec![[0; 64]; PCS_Z_RINGS * lay.mp];
        let cpu = |digits: &[i8]| {
            let row = DigitWeights::new(&weights);
            let rings = digits.as_chunks::<PM60_D>().0;
            // Blocks are independent until their plane-major scatter.
            let partial = |j: usize| {
                let start = j * lay.r_blk;
                row.partial(&rings[start..shape.size.min(start + lay.r_blk)], privacy)
            };
            let shared = current.repeated.iter().position(|&same| same).map(partial);
            (0..lay.m)
                .into_par_iter()
                .map(|j| {
                    if current.repeated.get(j) == Some(&true) {
                        shared.unwrap()
                    } else {
                        partial(j)
                    }
                })
                .collect::<Vec<_>>()
        };
        let host_reason = if current.resident.is_some() {
            "unsupported"
        } else {
            "no_resident_digits"
        };
        let partials = match current.resident.as_ref().map(|h| h.partials(&weights)) {
            Some(Ok(v)) if v.len() == lay.m => {
                routes.event("partials", "resident", "accepted");
                v
            }
            Some(Ok(_)) => return Err(ProveError::Layout),
            None | Some(Err(ProveError::Unsupported)) if codes.is_some() => {
                routes.event("partials", "host_replay", host_reason);
                let row = DigitWeights::new(&weights);
                let width = lay.r_blk / PLANES;
                (0..lay.m)
                    .into_par_iter()
                    .map_init(
                        || Zeroizing::new(Vec::new()),
                        |buf, j| {
                            expand_codes(codes.unwrap(), j * width, (j + 1) * width, buf);
                            row.partial(buf.as_chunks::<PM60_D>().0, privacy)
                        },
                    )
                    .collect()
            }
            None => {
                routes.event("partials", "host_dense", "no_resident_digits");
                cpu(&current.digits)
            }
            Some(Err(ProveError::Unsupported)) => {
                routes.event("partials", "host_download", "unsupported");
                current.digits.resize(shape.size * 64, 0);
                current
                    .resident
                    .as_ref()
                    .unwrap()
                    .download(&mut current.digits)?;
                cpu(&current.digits)
            }
            Some(Err(e)) => return Err(e),
        };
        for (j, vals) in partials.iter().enumerate() {
            for (k, value) in vals.iter().enumerate() {
                for (l, &limb) in value.0.iter().enumerate() {
                    for (d, digit) in decomp_u60(limb).into_iter().enumerate() {
                        z[(4 * l + d) * lay.mp + j][k] = digit;
                    }
                }
            }
        }
        drop(partials);
        timer.next("z_tree");
        let z = if lay.compact() {
            vec![z]
        } else {
            PcsTree::build_levels(key, z, privacy)
        };
        let z = hide_tree(z, key, &[], privacy)?;
        roots.extend_from_slice(&z.root);
        tr.absorb_rings(b"layer/u-z", &z.root);
        let c = fold_challenges(tr, b"layer/fold", lay.m);
        timer.next("fold_blocks");
        let folded = match current.resident.as_ref().map(|h| {
            let mut out = Zeroizing::new(vec![[0; 64]; lay.r_blk]);
            h.fold(&c, &mut out).map(|()| out)
        }) {
            Some(Ok(v)) => {
                routes.event("fold_blocks", "resident", "accepted");
                v
            }
            None | Some(Err(ProveError::Unsupported)) if codes.is_some() => {
                routes.event("fold_blocks", "host_replay", host_reason);
                let mut out = Zeroizing::new(vec![[0i64; PM60_D]; lay.r_blk]);
                let mut buf = Zeroizing::new(Vec::new());
                const BLOCKS: usize = 32;
                let width = lay.r_blk / PLANES;
                for first in (0..lay.m).step_by(BLOCKS) {
                    let end = lay.m.min(first + BLOCKS);
                    expand_codes(codes.unwrap(), first * width, end * width, &mut buf);
                    let part = fold_digits(
                        &c[first..end],
                        lay.r_blk,
                        &buf,
                        current.repeated.get(first..end).unwrap_or_default(),
                        privacy,
                    );
                    for (sum, &x) in out.as_flattened_mut().iter_mut().zip(part.as_flattened()) {
                        *sum += x;
                    }
                }
                out
            }
            None | Some(Err(ProveError::Unsupported)) => {
                let path = if current.digits.is_empty() {
                    "host_download"
                } else {
                    "host_dense"
                };
                routes.event("fold_blocks", path, host_reason);
                if current.digits.is_empty() {
                    current.digits.resize(shape.size * 64, 0);
                    current
                        .resident
                        .as_ref()
                        .ok_or(ProveError::Layout)?
                        .download(&mut current.digits)?;
                }
                fold_digits(&c, lay.r_blk, &current.digits, &current.repeated, privacy)
            }
            Some(Err(e)) => return Err(e),
        };
        timer.next("release_digits");
        drop(current.resident.take());
        drop(current.digits);
        drop(current.replay_bank);
        drop(previous);
        timer.next("repack");
        let mut data = Zeroizing::new(vec![[0; 64]; lay.next.data]);
        for (i, x) in folded.iter().enumerate() {
            for (a, &b) in data[lay.w.offset + i].iter_mut().zip(x) {
                *a = i16::try_from(b).map_err(|_| ProveError::Response)? as i32;
            }
        }
        for (i, (spec, levels, lo)) in [
            (&lay.t, &tree.levels[1..], &tree.root_lo),
            (&lay.z, &z.levels[..], &z.root_lo),
        ]
        .into_iter()
        .enumerate()
        {
            if spec.len() != levels.len() {
                return Err(ProveError::Layout);
            }
            for (&(seg, len, _, _), level) in spec.iter().zip(levels) {
                data[seg.offset..][..len].copy_from_slice(level);
            }
            data[lay.low[i].offset..][..PCS_ULO_RINGS].copy_from_slice(lo);
        }
        drop(timer);
        let next = Committed::new(
            key,
            lay.next,
            &|i| data[i],
            profile,
            privacy,
            engine,
            None,
            routes.next(lay.next.data),
        )?;
        roots.extend_from_slice(&next.roots);
        tr.absorb_rings(b"layer/next", &next.roots);
        let checks = Checks::new(tr, &lay, &c, &end, [&tree.root, &z.root]);
        let _span = spliff_verify::profile::Span::new("layer_linear");
        let coins: Vec<_> = c.iter().map(|a| a.map(i32::from)).collect();
        let ops = operators(key, &lay, &coins, &end, &checks);
        claim = checks.target;
        let mask = LinearMask::new(&next.linear, &mut claim);
        (point, scale) = layer_sumcheck(ops, &data, tr, sink, checks.target, Some(mask), privacy)
            .ok_or(ProveError::Sumcheck)?;
        previous = next.replay_bank.is_some().then_some(data);
        current = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::pcs::{draw_e4_vec, run_e4_sumcheck, E4Cursor};

    #[test]
    fn balanced_planes_and_lookup_counts() {
        use PrivacyMode::*;
        for narrow in [true, false] {
            let n = if narrow { 512 } else { 1024 };
            let bias = (n * PM60_D / 2) as i32;
            let lay = logup::Layout::new(Shape::new(n, narrow).unwrap());
            let read = |i| core::array::from_fn(|k| ((i % n) * PM60_D + k) as i32 - bias);
            let fast = leaf_vector(lay, narrow, &read, ZkStructuralZeroSkip).unwrap();
            let dense = leaf_vector(lay, narrow, &read, ZkConstantTime).unwrap();
            let end = lay.digits + lay.counts;
            assert_eq!(fast[..end], dense[..end]);
            assert_ne!(fast[end..], dense[end..]);
            let mut hist = vec![0; lay.bins];
            let hi = bias / 4096;
            for (i, pair) in fast[..lay.digits]
                .as_flattened()
                .chunks_exact(2)
                .enumerate()
            {
                assert!((-2048..2048).contains(&pair[0]));
                assert!((-hi..hi).contains(&pair[1]));
                assert_eq!(
                    pair[0] + 4096 * pair[1] + 2048,
                    read(i / PM60_D)[i % PM60_D]
                );
                hist[(pair[0] + 2048) as usize] += 1;
                hist[4096 + (pair[1] + hi) as usize] += 1;
            }
            for (m, pair) in hist
                .iter()
                .zip(fast[lay.digits..end].as_flattened().chunks_exact(2))
            {
                assert_eq!(*m, pair[0] + 4096 * pair[1]);
            }
            for bad in [-bias - 1, bias] {
                assert!(
                    leaf_vector(lay, narrow, &|_| [bad; PM60_D], ZkStructuralZeroSkip).is_err()
                );
            }
        }
    }

    #[test]
    fn logup_dense_histogram_matches_repeated_and_ragged_inputs() {
        for hi in [4, 8] {
            let mut pairs = vec![[-2048, -hi]; 64 * 33];
            pairs
                .extend((0..64 * 7).map(|i| [2047 - (i * 97 % 4096), hi - 1 - (i * 3 % (2 * hi))]));
            let bins = logup::RADIX + 2 * hi as usize;
            let mut expected = vec![0; bins];
            for &[x, y] in &pairs {
                expected[(x + 2048) as usize] += 1;
                expected[logup::RADIX + (y + hi) as usize] += 1;
            }
            assert_eq!(*dense_leaf_histogram(&pairs, bins).unwrap(), expected);
        }
    }

    #[test]
    fn logup_leaf_roundtrip() {
        use spliff_verify::{hiding::masks::mask_terms, pcs::e4_dot};
        let key = PcsKey::universal();
        for (n, narrow, mode) in [
            (1, true, PrivacyMode::ZkConstantTime),
            (61, true, PrivacyMode::ZkConstantTime),
            (129, true, PrivacyMode::ZkStructuralZeroSkip),
            (3063, false, PrivacyMode::ZkStructuralZeroSkip),
        ] {
            let shape = Shape::new(n, narrow).unwrap();
            let layout = logup::Layout::new(shape);
            let bias = if narrow { 16384 } else { 32768 };
            let data: Vec<Ring> = (0..n)
                .map(|i| {
                    core::array::from_fn(|k| ((i * PM60_D + k) as i32 * 17) % (2 * bias) - bias)
                })
                .collect();
            let mut tr = Transcript::cascade();
            let start = std::time::Instant::now();
            let cm = Committed::new(
                key,
                shape,
                &|i| data[i],
                TerminalProfile::ZeroAbortZk,
                mode,
                None,
                None,
                Routes::default(),
            )
            .unwrap();
            tr.absorb_rings(b"test", &cm.roots);
            let point = draw_e4_vec(&mut tr, b"point", vars(n));
            let scale = tr.draw_e4(b"scale");
            let claim = scale
                .mul(eval_rings_e4(&data, &point))
                .sub(mask_terms(&point, E4::ZERO, 0).eval(&cm.linear).unwrap());
            let linear = Linear::new(shape, &point, scale, claim);
            let mut verifier = tr.clone();
            let mut sink = E4Sink::default();
            let opening = open_columns(
                cm.columns.unwrap(),
                &cm.roots,
                &mut tr,
                &mut sink,
                &linear,
                &cm.masks,
                mode,
            )
            .unwrap();
            eprintln!(
                "leaf logical={n} columns={} mode={mode:?} elapsed={:?}",
                layout.columns(),
                start.elapsed()
            );
            assert_eq!(sink.buf.len(), layout.words());
            let wire = sink.finish();
            let mut reader = E4Cursor::new(&wire);
            let leaf = verify(
                key,
                &mut verifier,
                &mut &[][..],
                &mut reader,
                shape,
                &cm.roots,
                point,
                scale,
                claim,
            )
            .unwrap();
            reader.finish().unwrap();
            assert_eq!(leaf.value, opening.leaf.value);
            assert_eq!(leaf.root, opening.leaf.root);
            assert_eq!(leaf.weights, opening.leaf.weights);
            assert_eq!(tr.squeeze_digest(b"end"), verifier.squeeze_digest(b"end"));
            assert_eq!(leaf.weights.len(), layout.width());
            let (rows, low) = opening.data.split_at(layout.width());
            let actual: Vec<_> = rows
                .as_flattened()
                .iter()
                .map(|&v| E4::from_scalar(signed60(v.into())))
                .collect();
            assert_eq!(leaf.value, e4_dot(leaf.weights.as_flattened(), &actual));
            let root = BlockScratch::default().commit(key, rows.iter().copied(), mode);
            for k in 0..PCS_RANK {
                for i in 0..PM60_D {
                    assert_eq!(
                        root[k][i],
                        add60(leaf.root[k][i], signed60(low[k][i].into()))
                    );
                }
            }
        }
    }

    #[test]
    fn logup_rejects_inconsistent_counts_and_digits() {
        let lay = logup::Layout::new(Shape::new(1, true).unwrap());
        let input = leaf_vector(
            lay,
            true,
            &|_| [0; PM60_D],
            PrivacyMode::ZkStructuralZeroSkip,
        )
        .unwrap();
        let pads = Zeroizing::new(logup::CODEC.values(&input[lay.digits + lay.counts..]));
        for (at, value) in [(0, 2048), (1, 4), (lay.digits * PM60_D, 1)] {
            let mut bad = input.clone();
            bad.as_flattened_mut()[at] = value;
            let mut tr = Transcript::cascade();
            let coins = logup::challenges(&mut tr).unwrap();
            let mut tree = range::logup::Fractions::new(lay, bad.as_flattened(), coins);
            let mut empty = E4Cursor::new(&[]);
            let mut session = Session::prove(&mut empty, &pads);
            assert!(
                logup::reduce(&mut tr, &mut session, Some(&mut tree), lay, coins, E4::ZERO)
                    .is_none()
            );
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn striped_commitments_match_wide_cpu_with_ragged_tail() {
        let key = PcsKey::universal();
        for width in [4096, MAX_WIDTH] {
            let mut digits = vec![[0i8; PM60_D]; width + PCS_BLOCK + 3];
            // Distinguish all four key stripes, the two block indices and
            // the short tail. Only transform live rings in this reference.
            for i in (0..digits.len()).step_by(PCS_BLOCK) {
                digits[i][i / PCS_BLOCK] = -2;
                digits[i + 2][63] = 1;
            }
            let got = striped_blocks(key, width, digits.as_flattened(), |matrix, input| {
                assert_eq!(matrix.len(), PCS_RANK * PCS_BLOCK);
                let mut images = Vec::new();
                for block in input.chunks_exact(PCS_BLOCK * PM60_D) {
                    let mut image = [[0; 128]; PCS_RANK];
                    for (i, ring) in block.as_chunks::<PM60_D>().0.iter().enumerate() {
                        if *ring != [0; PM60_D] {
                            let w = ntt16::forward_radix4(ring);
                            for (k, row) in image.iter_mut().enumerate() {
                                for (j, v) in row.iter_mut().enumerate() {
                                    *v = add60(*v, mul60(w[j], matrix[k * PCS_BLOCK + i][j]));
                                }
                            }
                        }
                    }
                    images.push(image);
                }
                Ok(images)
            })
            .unwrap();
            assert_eq!(got.len(), 2);
            for (row, block) in got.into_iter().zip(digits.chunks(width)) {
                assert_eq!(
                    row.map(PcsKey::finish_frequency_dot),
                    key.commit_block_radix4(block, false)
                );
            }
        }
    }

    #[test]
    fn split_digit_partials_match_full_width() {
        let mut tr = Transcript::cascade();
        let mut weights = draw_e4_vec(&mut tr, b"row", MAX_WIDTH);
        weights[..128].fill(E4([P60 - 1; 4]));
        let split: Vec<_> = weights.iter().copied().map(Weight::new).collect();
        let prepared = DigitWeights::new(&weights);
        let rings: Vec<[i8; 64]> = (0..MAX_WIDTH)
            .map(|i| match i {
                0..128 => [-2; 64],
                _ if i % 5 == 0 => [0; 64],
                _ => core::array::from_fn(|k| ((i * 7 + k) % 4) as i8 - 2),
            })
            .collect();
        for n in [1, 127, 2047, 2048, 4096, 8191, MAX_WIDTH] {
            for mode in [
                PrivacyMode::ZkStructuralZeroSkip,
                PrivacyMode::ZkConstantTime,
            ] {
                let want =
                    block_partial(&weights, rings[..n].iter().map(|r| r.map(i32::from)), mode);
                assert_eq!(digit_partial(&split, &rings[..n], mode), want);
                assert_eq!(prepared.partial(&rings[..n], mode), want);
            }
        }
    }

    #[test]
    #[ignore = "paired release microbenchmark, run with --ignored --nocapture"]
    fn bench_digit_kernels() {
        use std::{hint::black_box, time::Instant};

        const BLOCKS: usize = 512;
        let mut tr = Transcript::cascade();
        let coins = fold_challenges(&mut tr, b"fold", BLOCKS);
        let wide: Vec<_> = coins.iter().map(|c| c.map(i32::from)).collect();
        let weights = draw_e4_vec(&mut tr, b"row", PCS_BLOCK);
        let split: Vec<_> = weights.iter().copied().map(Weight::new).collect();
        let prepared = DigitWeights::new(&weights);
        let mut rings = vec![[0i8; 64]; BLOCKS * PCS_BLOCK];
        let mut stream = blake3::Hasher::new().finalize_xof();
        for ring in &mut rings {
            let mut bytes = [0; 64];
            stream.fill(&mut bytes);
            *ring = bytes.map(|b| (b & 3) as i8 - 2);
        }
        let mode = PrivacyMode::ZkStructuralZeroSkip;
        let digits = rings.as_flattened();
        let partials = |fast| {
            rings
                .par_chunks(PCS_BLOCK)
                .map(|r| {
                    if fast {
                        prepared.partial(r, mode)
                    } else {
                        digit_partial(&split, r, mode)
                    }
                })
                .collect::<Vec<_>>()
        };
        let fold = |fast| {
            if fast {
                fold_digits(&coins, PCS_BLOCK, digits, &[], mode)
            } else {
                fold_blocks(
                    &wide,
                    PCS_BLOCK,
                    rings.len(),
                    &|i| Committed::ring(digits, i),
                    mode,
                )
            }
        };
        assert_eq!(partials(false), partials(true));
        assert_eq!(fold(false), fold(true));
        eprintln!(
            "rings={} threads={}",
            rings.len(),
            rayon::current_num_threads()
        );
        for i in 0..7 {
            for fast in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                black_box(partials(fast));
                let p = start.elapsed();
                let start = Instant::now();
                black_box(fold(fast));
                let f = start.elapsed();
                eprintln!(
                    "fast={fast} partials_ms={:.3} fold_ms={:.3}",
                    p.as_secs_f64() * 1e3,
                    f.as_secs_f64() * 1e3
                );
            }
        }
    }

    #[test]
    fn signed_codec_bounds() {
        for narrow in [true, false] {
            let bias = if narrow { 16384 } else { 32768 };
            for x in [-bias, -bias + 1, -2, -1, 0, 1, bias - 2, bias - 1] {
                let d = digits(x, narrow).unwrap();
                let codes = range::CodeSource {
                    len: 3,
                    read: &|i| encode_ring([if i == 1 { x } else { 0 }; PM60_D], narrow),
                };
                let mut expanded = Vec::new();
                expand_codes(codes, 1, 5, &mut expanded);
                assert_eq!(expanded.len(), 2 * PM60_D * PLANES);
                for row in expanded.chunks_exact(PLANES).take(PM60_D) {
                    assert_eq!(row, d);
                }
                assert_eq!(
                    &expanded[PM60_D * PLANES..],
                    digits(0, narrow).unwrap().repeat(PM60_D)
                );
                assert!(d.iter().all(|v| (-2..=1).contains(v)));
                assert!(!narrow || (0..=1).contains(&d[7]));
                let sum = d.iter().rev().fold(0, |s, &v| 4 * s + i32::from(v));
                assert_eq!(sum + if narrow { -5462 } else { 10922 }, x);
            }
            assert!(digits(-bias - 1, narrow).is_none());
            assert!(digits(bias, narrow).is_none());
        }
    }

    #[test]
    fn repeated_digit_blocks_match_dense_commitment() {
        let key = PcsKey::universal();
        // The tree uses shorter blocks at small sizes. Use the width of
        // an internal radix-four layer, plus a ragged final block.
        let len = PCS_BLOCK * 33 + 7;
        let lay = Layer::new(Shape {
            data: len / PLANES,
            size: len,
            narrow: true,
        })
        .unwrap();
        assert_eq!(block_width_for_tree(len), PCS_BLOCK);
        let mut repeated = vec![true; len / lay.r_blk];
        repeated[1] = false;
        for narrow in [true, false] {
            let zero = digits(0, narrow).unwrap();
            let mut data = zero.repeat(len * PM60_D / PLANES);
            data[lay.r_blk * PM60_D] = 1;
            let read = |i| Committed::ring(&data, i);
            let levels = Committed::digit_levels(
                key,
                &lay,
                &data,
                PrivacyMode::ZkStructuralZeroSkip,
                &repeated,
                None,
                None,
                Routes::default(),
            )
            .unwrap();
            let dense = vec![
                Vec::new(),
                commit_level(len, lay.r_blk, lay.mp, &[], |scratch, range| {
                    scratch.commit(key, range.map(read), PrivacyMode::ZkConstantTime)
                }),
            ];
            assert_eq!(levels, dense);
            assert_eq!(levels[1][0], levels[1][2]);
            assert_ne!(levels[1][0], levels[1][1]);
        }
    }

    #[test]
    fn hidden_source_matches_materialized_tree() {
        let key = PcsKey::universal();
        let len = PCS_LEAF_MAX + 1;
        let get = |i| if i == len - 1 { [-3; 64] } else { [0; 64] };
        let bank = [[5; 64]];
        for mode in [
            PrivacyMode::ZkConstantTime,
            PrivacyMode::ZkStructuralZeroSkip,
        ] {
            let levels = PcsTree::source_levels(key, len, &get, None, mode, &[]).unwrap();
            let tree = hide_tree(levels, key, &bank, mode).unwrap();
            assert!(tree.levels[0].is_empty());
            let full = PcsTree::commit_with(key, (0..len).map(get).collect(), mode);
            let top = tree.levels.last().unwrap();
            let data = full.levels.last().unwrap();
            assert_eq!(&top[..data.len()], data);
            assert_eq!(top[data.len()], bank[0]);
            let blind = &top[data.len() + 1..];
            assert_eq!(blind.len(), 51);
            assert!(blind
                .as_flattened()
                .iter()
                .all(|v| (-16384..16384).contains(v)));
            let expected = PcsTree::commit_with(key, top.clone(), mode);
            assert_eq!(tree.root, expected.root);
            assert_eq!(tree.root_lo, expected.root_lo);
        }
    }

    // Check all compact widths, the first padded tree and the next
    // multi-level layout without materializing the full input.
    #[test]
    fn recursive_linear_codec() {
        for size in [
            LEAF_MAX,
            32 * 1024,
            64 * 1024,
            128 * 1024,
            512 * 1024,
            1024 * 1024,
        ] {
            check_recursive_linear_codec(Shape::new(size / PLANES, true).unwrap());
        }
    }

    fn check_recursive_linear_codec(shape: Shape) {
        let key = PcsKey::universal();
        let lay = Layer::new(shape).unwrap();
        let mut tr = Transcript::new(&[16; 32], &[32; 32]);
        let r = draw_e4_vec(&mut tr, b"r", vars(shape.size));
        let mut t = vec![[0; 64]; PCS_GAMMA * lay.mp];
        let mut z = vec![[0; 64]; PCS_Z_RINGS * lay.mp];
        let mut one = [0; 64];
        one[0] = 1;
        let image = key.commit_block_coeff_dense(&[ring_to_slots(&one)]);
        for j in 0..lay.m {
            put_image(
                &mut t,
                lay.mp,
                j,
                if j == 0 { &image } else { &[[0; 64]; PCS_RANK] },
            );
            for row in z.chunks_exact_mut(lay.mp) {
                row[j] = [-16384; 64];
            }
        }
        let partial = eq_e4(&r[6..lay.split()])[0];
        for (l, v) in partial.0.into_iter().enumerate() {
            for (d, digit) in decomp_u60(v).into_iter().enumerate() {
                z[(4 * l + d) * lay.mp][0] = digit;
            }
        }
        let (bank, masks) = pads(shape.masks()).unwrap();
        let privacy = PrivacyMode::ZkStructuralZeroSkip;
        let t = if lay.compact() {
            vec![t]
        } else {
            PcsTree::build_levels(key, t, privacy)
        };
        let z = if lay.compact() {
            vec![z]
        } else {
            PcsTree::build_levels(key, z, privacy)
        };
        let t = hide_tree(t, key, &bank, privacy).unwrap();
        let z = hide_tree(z, key, &[], privacy).unwrap();
        let clear = r.iter().fold(E4::ONE, |s, &x| s.mul(E4::ONE.sub(x)));
        let w = clear.add(masks[shape.masks() - 1].mul(spliff_verify::range::p2(r[0])));
        let residual = spliff_verify::range::mask_weights(&r, false)
            .iter()
            .fold(E4::ZERO, |s, &(i, c)| s.add(c.mul(masks[i as usize])));
        let end = Endpoint::new(&mut tr, r, residual, w, E4::ZERO);
        let c = fold_challenges(&mut tr, b"c", lay.m);
        let coins: Vec<_> = c.iter().map(|a| a.map(i32::from)).collect();
        let mut data = vec![[0; 64]; lay.next.data];
        data[lay.w.offset] = coins[0];
        for (i, (levels, tree)) in [(&lay.t, &t), (&lay.z, &z)].into_iter().enumerate() {
            for (&(seg, len, _, _), rows) in levels.iter().zip(&tree.levels) {
                data[seg.offset..][..len].copy_from_slice(rows);
            }
            data[lay.low[i].offset..][..PCS_ULO_RINGS].copy_from_slice(&tree.root_lo);
        }
        let ch = Checks::new(&mut tr, &lay, &c, &end, [&t.root, &z.root]);
        let ops = operators(key, &lay, &coins, &end, &ch);
        let mut io = E4Sink::default();
        let mut statement = ch.target;
        let (_, fresh) = pads(2 * vars(lay.next.data)).unwrap();
        let mask = LinearMask::new(&fresh, &mut statement);
        let mut vt = tr.clone();
        let (r, scale) =
            layer_sumcheck(ops, &data, &mut tr, &mut io, ch.target, Some(mask), privacy).unwrap();
        let wire = io.finish();
        let mut cursor = E4Cursor::new(&wire);
        let (rv, claim) = run_e4_sumcheck(
            &mut vt,
            &mut cursor,
            b"pcs/sc",
            vars(lay.next.data),
            ch.target,
        )
        .unwrap();
        cursor.finish().unwrap();
        assert_eq!(rv, r);
        assert_eq!(claim, statement);
        assert_eq!(scale, ch.eval(key, &lay, &c, &end, &r));
    }
}
