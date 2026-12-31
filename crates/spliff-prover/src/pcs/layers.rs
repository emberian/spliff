//! Hiding radix-four commitments. The only public block evaluations
//! are the padded partials of the final column fold.
use super::*;
use crate::{range, ProveError};
use spliff_core::TerminalProfile;
use spliff_verify::{
    hiding::masks::{Masker, PadCodec},
    pcs::layers::*,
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
    profile: TerminalProfile,
    privacy: PrivacyMode,
) -> Result<PcsTree> {
    let _span = spliff_verify::profile::Span::new("hide_tree");
    let top = levels.last_mut().ok_or(ProveError::Layout)?;
    let start = top.len() + bank.len();
    if start + BLIND > PCS_BLOCK {
        return Err(ProveError::Layout);
    }
    top.reserve(bank.len() + BLIND);
    top.extend_from_slice(bank);
    top.resize(start + BLIND, [0; 64]);
    blind(&mut top[start..], profile, 1)?;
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

struct Columns {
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
) -> ([Ring60; IMAGE], [Ring; PCS_RANK]) {
    let input = std::iter::repeat_n([0; 64], offset).chain(rows.iter().copied());
    let full = BlockScratch::default().commit(key, input, privacy);
    let words = core::array::from_fn(|k| {
        full[k % PCS_RANK].map(|v| (v >> (DROP + 32 * (k / PCS_RANK) as u32)) & 0xffff_ffff)
    });
    let low = full.map(|r| r.map(|v| (v & ((1 << DROP) - 1)) as i32 - (1 << (DROP - 1))));
    (words, low)
}

impl Columns {
    fn commit(
        key: &PcsKey,
        digits: &[i8],
        bank: &[Ring],
        profile: TerminalProfile,
        privacy: PrivacyMode,
    ) -> Result<(Self, Vec<Ring60>)> {
        let n = digits.len().div_ceil(COLUMN * 64);
        let mut data = Zeroizing::new(vec![[0; 64]; n * MASK_START]);
        let mut partials = Zeroizing::new(vec![[E4::ZERO; 64]; n]);
        let mut low = Zeroizing::new(vec![[0; 64]; (n + 1) * PCS_RANK]);
        let mut images = vec![[0; 64]; (n + 1) * IMAGE];
        data.par_chunks_mut(MASK_START)
            .zip(partials.par_iter_mut())
            .zip(low.par_chunks_mut(PCS_RANK))
            .zip(images.par_chunks_mut(IMAGE))
            .enumerate()
            .try_for_each(|(j, (((rows, q), lo), words))| {
                for (dst, &d) in rows[..COLUMN]
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(&digits[j * COLUMN * 64..])
                {
                    *dst = i32::from(d);
                }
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
                blind(&mut rows[BLIND_START..], profile, 3)?;
                let (w, r) = image(key, rows, 0, privacy);
                words.copy_from_slice(&w);
                lo.copy_from_slice(&r);
                Ok::<_, ProveError>(())
            })?;
        let mut masks = Zeroizing::new(vec![[0; 64]; LEAF_WIDTH - BLIND_START]);
        let (blind_rows, pads) = masks.split_at_mut(MASK_START - BLIND_START);
        pads[..bank.len()].copy_from_slice(bank);
        blind(blind_rows, profile, 3)?;
        let (words, lo) = image(key, &masks, BLIND_START, privacy);
        images[n * IMAGE..].copy_from_slice(&words);
        low[n * PCS_RANK..].copy_from_slice(&lo);
        Ok((
            Self {
                data,
                partials,
                masks,
                low,
            },
            images,
        ))
    }
}

pub(crate) struct Committed {
    shape: Shape,
    digits: Zeroizing<Vec<i8>>,
    repeated: Vec<bool>,
    pub linear: Zeroizing<Vec<E4>>,
    masks: Zeroizing<Vec<E4>>,
    tree: Option<PcsTree>,
    columns: Option<Columns>,
    pub roots: Vec<Ring60>,
}

impl Committed {
    pub fn new(
        key: &PcsKey,
        shape: Shape,
        read: &RingReader<'_>,
        profile: TerminalProfile,
        privacy: PrivacyMode,
        resident: Option<&mut (dyn crate::stage1::ResidentFold + '_)>,
    ) -> Result<Self> {
        let (bank, linear) = pads(2 * vars(shape.data))?;
        let (mask_bank, masks) = pads(shape.masks())?;
        let mut timer = spliff_verify::profile::Span::new("digits");
        let mut data = Zeroizing::new(vec![0i8; shape.size * 64]);
        data.par_chunks_mut(64 * PLANES)
            .enumerate()
            .try_for_each(|(i, chunk)| {
                let row = if i < shape.data {
                    read(i)
                } else {
                    bank.get(i - shape.data).copied().unwrap_or([0; 64])
                };
                for (dst, x) in chunk.chunks_exact_mut(PLANES).zip(row) {
                    dst.copy_from_slice(&digits(x, shape.narrow).ok_or(ProveError::InvalidRow)?);
                }
                Ok::<_, ProveError>(())
            })?;
        // The encoding of zero depends on the sign plane. Only complete
        // blocks can reuse the same image and the same partial evaluation.
        let repeated = if !shape.leaf() && skips_zero_rings(privacy) {
            let zero = digits(0, shape.narrow).unwrap();
            data.par_chunks_exact(PCS_BLOCK * PM60_D)
                .map(|block| block.chunks_exact(PLANES).all(|d| d == zero))
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(feature = "folded-profile")]
        if shape.narrow && privacy == PrivacyMode::ZkStructuralZeroSkip {
            timer.next("census");
            let rows = &data[..shape.data * 64 * PLANES];
            let zero = rows
                .par_chunks_exact(64 * PLANES)
                .filter(|r| {
                    r.chunks_exact(8)
                        .all(|d| d == [-2, -2, -2, -2, -2, -2, -2, 1])
                })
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
        timer.next(if shape.leaf() {
            "columns"
        } else if shape.narrow {
            "w0_source"
        } else {
            "next_source"
        });
        let (tree, columns, roots) = if shape.leaf() {
            let (cols, roots) = Columns::commit(key, &data, &mask_bank, profile, privacy)?;
            (None, Some(cols), roots)
        } else {
            let levels = PcsTree::source_levels(
                key,
                shape.size,
                &|i| Self::ring(&data, i),
                resident,
                privacy,
                &repeated,
            )?;
            timer.next("hide_source");
            let tree = hide_tree(levels, key, &mask_bank, profile, privacy)?;
            let roots = tree.root.to_vec();
            (Some(tree), None, roots)
        };
        Ok(Self {
            shape,
            digits: data,
            repeated,
            linear,
            masks,
            tree,
            columns,
            roots,
        })
    }
    fn ring(digits: &[i8], i: usize) -> Ring {
        core::array::from_fn(|k| i32::from(digits[64 * i + k]))
    }
}

pub(crate) struct Opening {
    pub data: Zeroizing<Vec<Ring>>,
    pub leaf: Leaf,
}

fn open_columns(
    cols: Columns,
    roots: &[Ring60],
    tr: &mut Transcript,
    sink: &mut E4Sink,
    linear: &Linear<'_>,
    v: &Vanish,
    r: &[E4],
    claim: E4,
    privacy: PrivacyMode,
) -> Result<Opening> {
    let _span = spliff_verify::profile::Span::new("open_columns");
    let x = *r.last().ok_or(ProveError::Layout)?;
    let weights = eq_e4(&r[6..12]);
    let z: Vec<_> = cols
        .data
        .par_chunks_exact(MASK_START)
        .zip(cols.partials.par_iter())
        .map(|(rows, q)| {
            let z = block_partial(&weights, rows[..COLUMN].iter().copied(), privacy);
            core::array::from_fn(|k| z[k].add(x.mul(q[k])))
        })
        .collect();
    for &y in z.iter().flatten() {
        sink.push_e4(y)
    }
    let (leaf, coins) =
        finish_leaf(tr, roots, r, claim, &z, linear, v).ok_or(ProveError::Sumcheck)?;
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
    let mut data = Zeroizing::new(Vec::with_capacity(256));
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
        base: adj.key_columns(key, PCS_BLOCK, &ch.eta),
    }];
    let g = ch.gamma;
    let g2 = g.mul(g);
    let row = eq_e4(&end.r[6..17]);
    ops.push(LayerOp::sparse(
        row.into_iter()
            .enumerate()
            .map(|(i, w)| (lay.w.offset + i, w.mul(g)))
            .collect(),
        ch.u,
    ));
    let mut blocks = Vec::new();
    let mut entries = Vec::new();
    let cols = eq_e4(&end.r[17..]);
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

pub(crate) fn prove(
    engine: Option<&dyn crate::FusedTableEngine>,
    key: &PcsKey,
    tr: &mut Transcript,
    roots: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    mut current: Committed,
    mut point: Vec<E4>,
    mut scale: E4,
    mut claim: E4,
    profile: TerminalProfile,
    privacy: PrivacyMode,
) -> Result<Opening> {
    loop {
        let shape = current.shape;
        let linear = Linear::new(shape, &point, scale, claim);
        let v = Vanish::draw(tr, vars(shape.size), shape.narrow);
        let partials = current
            .columns
            .as_ref()
            .map_or(&[][..], |c| c.partials.as_slice());
        let (r, last, w) = range::prove(
            engine.filter(|_| privacy == PrivacyMode::ZkStructuralZeroSkip),
            privacy,
            tr,
            sink,
            &linear,
            &v,
            &current.digits,
            &current.masks,
            partials,
        )
        .ok_or(ProveError::Sumcheck)?;
        if let Some(cols) = current.columns {
            return open_columns(
                cols,
                &current.roots,
                tr,
                sink,
                &linear,
                &v,
                &r,
                last,
                privacy,
            );
        }
        let at = v.at(&r, linear.eval(&r), w);
        let end = Endpoint::new(tr, r, last, w, at);
        let tree = current.tree.ok_or(ProveError::Layout)?;
        let lay = Layer::new(shape).ok_or(ProveError::Layout)?;
        let mut timer = spliff_verify::profile::Span::new("partials");
        let row = eq_e4(&end.r[6..17]);
        let read = |i| Committed::ring(&current.digits, i);
        let mut z = vec![[0; 64]; PCS_Z_RINGS * lay.mp];
        // Blocks are independent until their plane-major scatter.
        let partial = |j: usize| {
            let start = j * PCS_BLOCK;
            block_partial(
                &row,
                (start..shape.size.min(start + PCS_BLOCK)).map(read),
                privacy,
            )
        };
        let shared = current.repeated.iter().position(|&same| same).map(partial);
        let partials: Vec<_> = (0..lay.m)
            .into_par_iter()
            .map(|j| {
                if current.repeated.get(j) == Some(&true) {
                    shared.unwrap()
                } else {
                    partial(j)
                }
            })
            .collect();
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
        let z = PcsTree::build_levels(key, z, privacy);
        let z = hide_tree(z, key, &[], profile, privacy)?;
        roots.extend_from_slice(&z.root);
        tr.absorb_rings(b"layer/u-z", &z.root);
        let c = fold_challenges(tr, b"layer/fold", lay.m);
        let coins: Vec<_> = c.iter().map(|a| a.map(i32::from)).collect();
        timer.next("fold_blocks");
        let folded = fold_blocks(&coins, PCS_BLOCK, shape.size, &read, privacy);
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
        let next = Committed::new(key, lay.next, &|i| data[i], profile, privacy, None)?;
        roots.extend_from_slice(&next.roots);
        tr.absorb_rings(b"layer/next", &next.roots);
        let checks = Checks::new(tr, &lay, &c, &end, [&tree.root, &z.root]);
        let _span = spliff_verify::profile::Span::new("layer_linear");
        let ops = operators(key, &lay, &coins, &end, &checks);
        claim = checks.target;
        let mask = LinearMask::new(&next.linear, &mut claim);
        (point, scale) = layer_sumcheck(ops, &data, tr, sink, checks.target, Some(mask), privacy)
            .ok_or(ProveError::Sumcheck)?;
        current = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::pcs::{draw_e4_vec, run_e4_sumcheck, E4Cursor};

    #[test]
    fn signed_codec_bounds() {
        for narrow in [true, false] {
            let bias = if narrow { 16384 } else { 32768 };
            for x in [-bias, -bias + 1, -2, -1, 0, 1, bias - 2, bias - 1] {
                let d = digits(x, narrow).unwrap();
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
        let len = PCS_BLOCK * 9 + 7;
        assert_eq!(block_width_for_tree(len), PCS_BLOCK);
        for narrow in [true, false] {
            let zero = digits(0, narrow).unwrap();
            let mut data = zero.repeat(len * PM60_D / PLANES);
            data[PCS_BLOCK * PM60_D] = 1;
            let read = |i| Committed::ring(&data, i);
            let levels = PcsTree::source_levels(
                key,
                len,
                &read,
                None,
                PrivacyMode::ZkStructuralZeroSkip,
                &[true, false, true, true, true, true, true, true, true],
            )
            .unwrap();
            let dense =
                PcsTree::source_levels(key, len, &read, None, PrivacyMode::ZkConstantTime, &[])
                    .unwrap();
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
        for (profile, n, mode) in [
            (
                TerminalProfile::ZeroAbortZk,
                64,
                PrivacyMode::ZkConstantTime,
            ),
            (
                TerminalProfile::StatisticalLhlZk,
                377,
                PrivacyMode::ZkStructuralZeroSkip,
            ),
        ] {
            let levels = PcsTree::source_levels(key, len, &get, None, mode, &[]).unwrap();
            let tree = hide_tree(levels, key, &bank, profile, mode).unwrap();
            assert!(tree.levels[0].is_empty());
            let full = PcsTree::commit_with(key, (0..len).map(get).collect(), mode);
            let top = tree.levels.last().unwrap();
            let data = full.levels.last().unwrap();
            assert_eq!(&top[..data.len()], data);
            assert_eq!(top[data.len()], bank[0]);
            let blind = &top[data.len() + 1..];
            assert_eq!(blind_rings(profile), n);
            assert!(blind[..n]
                .as_flattened()
                .iter()
                .all(|v| (-2..=1).contains(v)));
            assert!(blind[n..].iter().all(|r| *r == [0; 64]));
            let expected = PcsTree::commit_with(key, top.clone(), mode);
            assert_eq!(tree.root, expected.root);
            assert_eq!(tree.root_lo, expected.root_lo);
        }
    }

    // Model a single nonzero digit in the first block of the smallest
    // ragged recursive layout. Build T and Z directly, without expanding
    // the padded input or committing a second full digit vector.
    #[test]
    fn recursive_linear_codec() {
        let key = PcsKey::universal();
        let shape = Shape::new(LEAF_MAX / PLANES, true).unwrap();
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
        let partial = eq_e4(&r[6..17])[0];
        for (l, v) in partial.0.into_iter().enumerate() {
            for (d, digit) in decomp_u60(v).into_iter().enumerate() {
                z[(4 * l + d) * lay.mp][0] = digit;
            }
        }
        let (bank, masks) = pads(shape.masks()).unwrap();
        let profile = TerminalProfile::ZeroAbortZk;
        let privacy = PrivacyMode::ZkStructuralZeroSkip;
        let t = PcsTree::build_levels(key, t, privacy);
        let z = PcsTree::build_levels(key, z, privacy);
        let t = hide_tree(t, key, &bank, profile, privacy).unwrap();
        let z = hide_tree(z, key, &[], profile, privacy).unwrap();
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
