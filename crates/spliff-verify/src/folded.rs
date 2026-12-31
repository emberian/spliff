//! Standalone folded verification for PM60 and B4 receipts.
//!
//! Stage roots use fresh blinding rings and link, Gram and PCS messages
//! are tied to committed pads.
//! Both schedules check the projected rows and the Gram and link equations,
//! then reduce the combined vector through `pcs::layers` to a column opening.

use crate::{
    b4_folded::{self, Shape},
    hiding::{masks::PadCodec, Aff, Ledger},
    links::{
        fold::{Layout, TAU},
        protocol,
    },
    pcs::{
        aligned_tree_levels, digit_plane_dot, draw_e4_vec, e4_dot, e4_sum, eval_root_dot, layers,
        negacyclic_kernel, pack_aligned, run_e4_sumcheck, AlignedSeg, E4Cursor, PcsKey,
        PrefixBatch, TreeCheckParams, DIGIT_OFFSET, PCS_DIGITS, PCS_RANK, PCS_ULO_RINGS,
    },
    sumcheck::{bank_width, set_tie_mask, Rows, Targets},
    tensor_bin1::{eq_e4, TensorBin1, R as BIN1_R},
    terminal,
};
use alloc::{vec, vec::Vec};
use spliff_core::{
    field::*, wire::TIES, Ring60, SpliffProof, SrelBundle, TableSpec, Transcript, E4,
};

/// Stage-1 block commitment rank shared with the inner PCS key.
pub const S1_RANK: usize = PCS_RANK;
/// Width of a stage-one block in rings, using a prefix of the PCS key.
pub const S1_BLOCK: usize = 512;
pub const S1_GAMMA: usize = S1_RANK * PCS_DIGITS; // 48 digit rings per block image

pub const Z_BASE: u64 = 181;
pub const Z_HALF: i64 = 90;
pub const Y_BASE: u64 = 1024;
pub const Y_HALF: i64 = 512;
/// Only the committed Y tensor pads its per-column ring axis to a power of two.
pub const Y_COLUMN_RINGS: usize = (BIN1_R / PM60_D).next_power_of_two();
const _: () = assert!(BIN1_R.is_multiple_of(PM60_D));
/// Gram entries share the PCS digit range and offset. Four centered
/// radix-2^15 planes cover the full 60-bit integer range.
pub const G_DIGITS: usize = PCS_DIGITS;
pub const G_POWERS: [u64; G_DIGITS] = crate::pcs::DIGIT_POWERS;
pub const G_OFFSET: u64 = DIGIT_OFFSET;

fn eval_g_planes(point: &[E4]) -> E4 {
    digit_plane_dot(&eq_e4(point), &[E4::ONE])
}

#[inline(always)]
fn add_scaled_i64(dst: &mut E4, val: E4, k: i64) {
    if k == 1 {
        *dst = dst.add(val);
    } else if k == -1 {
        *dst = dst.sub(val);
    } else if k != 0 {
        *dst = dst.add(val.scale(signed60(i128::from(k))));
    }
}

/// Virtual cone row count for one panel of `spec` (physical wires + optional `active - wire`
/// on partial panels + the surviving bit checks for each nonlinear row).
pub fn table_v_count(spec: &TableSpec, has_partial: bool) -> usize {
    let mut n = spec.num_wires as usize;
    if has_partial {
        n = n.saturating_mul(2);
    }
    for g in &spec.constraints {
        if g.is_affine_bit() {
            n = n.saturating_add(1);
        } else if g.mul_pair.is_some() {
            n = n.saturating_add(2);
        } else if let Some(product) = g.bilinear() {
            n = n.saturating_add(product.cone_forms().count());
        }
    }
    n
}

/// Sum of `l * l + l` over the virtual cone rows of one panel, where `l`
/// is the L1 norm of a row as a form in the physical wires. On Boolean
/// wires such a row has magnitude at most `l` in every column, so this
/// bounds its share of a Gram entry plus its share of the diagonal sum.
/// Physical wires and their complements are bits themselves.
pub fn table_cone_weight(spec: &TableSpec, has_partial: bool) -> Option<u128> {
    let mut total = 2 * u128::from(spec.num_wires) * if has_partial { 2 } else { 1 };
    let mut add = |l: u128| {
        total = total.checked_add(l.checked_mul(l)?.checked_add(l)?)?;
        Some(())
    };
    let l1 = |form: &mut dyn Iterator<Item = (u32, i64)>| {
        form.map(|(_, k)| u128::from(k.unsigned_abs())).sum::<u128>()
    };
    for g in &spec.constraints {
        if g.is_linear() {
            continue;
        }
        if let Some(product) = g.bilinear() {
            for mut form in product.cone_forms() {
                add(l1(&mut form))?;
            }
        } else {
            let l = l1(&mut g.coefficients());
            add(l)?;
            if g.mul_pair.is_some() {
                // a + b - 2 * (the row's own form)
                add(2 + 2 * l)?;
            }
        }
    }
    Some(total)
}

/// Deterministic layout of `X_C`, `X_YGZ`, `X_Z`, and combined `W_0` for a folded proof.
#[derive(Clone, Debug)]
pub struct FoldedLayout {
    pub k: usize,
    pub log_k: usize,
    pub n: Vec<usize>,
    pub p_cnt: Vec<usize>,
    pub p_pad: Vec<usize>,
    pub w_rings: Vec<usize>,
    pub w_pad_rings: Vec<usize>,
    pub sb_cnt: Vec<usize>,
    pub sb_pad: Vec<usize>,
    pub v_cnt: Vec<usize>,
    pub has_partial: Vec<bool>,
    pub t_bits: usize,
    pub p_bits: usize,
    pub v_bits: usize,
    pub w_bits_max: usize,
    pub log_j: usize,
    pub non_linear: bool,
    /// Active column chain length `L >= 2` for the zero-sumcheck Off-Diagonal Gram
    /// cross-column equality check (`0` when disabled or vacuously `<= 1` column).
    pub uniform_chain: usize,

    // Segments inside `X_C`
    /// Consecutive panels sharing the 512-ring key for narrow tables.
    pub c_pack: Vec<usize>,
    pub c_segs: Vec<AlignedSeg>,
    pub c_total: usize,
    pub link_pads: usize,
    pub link_base: usize,

    // Segments inside `X_YGZ`
    pub y_seg: AlignedSeg,
    pub y_stride_rings: usize,
    pub g_seg: AlignedSeg,
    pub g_stride_rings: usize,
    pub mask_seg: AlignedSeg,
    pub ygz_total: usize,

    // Segments inside `X_Z`
    /// Number of signed digits per response, before padding the TAU axis.
    pub z_digits: usize,
    pub z_segs: Vec<AlignedSeg>,
    pub z_total: usize,

    // Tree levels of `X_C`, `X_YGZ`, `X_Z` + their 24-ring `u_lo` segments packed inside combined `W_0`
    pub w0_c_levels: Vec<(AlignedSeg, usize, usize, usize)>,
    pub w0_ygz_levels: Vec<(AlignedSeg, usize, usize, usize)>,
    pub w0_z_levels: Vec<(AlignedSeg, usize, usize, usize)>,
    pub w0_c_ulo: AlignedSeg,
    pub w0_ygz_ulo: AlignedSeg,
    /// Empty when W0 commits to Z directly.
    pub w0_z_ulo: AlignedSeg,
    pub w0_total: usize,
}

impl FoldedLayout {
    /// Native B4 kernels address one table inside a shared fold.
    /// Validate the stack before using its dimensions for device buffers.
    pub fn b4_geometry(&self, t: usize) -> Option<(usize, usize, usize)> {
        let wr = *self.w_rings.get(t)?;
        let pack = *self.c_pack.get(t)?;
        let panels = *self.p_cnt.get(t)?;
        let full = b4_folded::panel_pack(wr, panels)?;
        (self.k.is_power_of_two()
            && self.k <= 1024
            && self.z_digits == 1
            && (pack == full || (self.n.len() == 1 && pack == full.min(b4_folded::SINGLE_PACK))))
        .then_some((wr, pack, panels))
    }

    pub fn c_panels(&self, t: usize) -> usize {
        self.p_cnt[t].div_ceil(self.c_pack[t])
    }

    pub fn c_stride(&self, t: usize) -> usize {
        self.p_pad[t] / self.c_pack[t] * self.sb_pad[t] * self.k
    }

    /// First logical bit of a physical panel in the factored projection.
    pub fn j_base(&self, t: usize, p: usize) -> u64 {
        (((t as u64) << self.p_bits) | p as u64) << self.w_bits_max
    }

    /// The terminal opens this many rings plus the twelve low remainders.
    pub fn terminal_rings(&self) -> usize {
        layers::leaf_width(self.w0_total).unwrap_or(0)
    }

    pub fn gram_vars(&self) -> usize {
        self.v_bits + self.p_bits + self.t_bits
    }

    pub fn new(s: &SrelBundle, l: &Layout) -> Option<Self> {
        Self::for_schedule(s, l, None)
    }

    pub fn for_schedule(s: &SrelBundle, l: &Layout, b4: Option<&Shape>) -> Option<Self> {
        Self::with_projection(s, l, b4, 0)
    }

    pub fn with_projection(
        s: &SrelBundle,
        l: &Layout,
        b4: Option<&Shape>,
        ports: usize,
    ) -> Option<Self> {
        Self::with_shapes(s, l, b4.map(core::slice::from_ref), ports)
    }

    pub fn with_shapes(
        s: &SrelBundle,
        l: &Layout,
        b4: Option<&[Shape]>,
        ports: usize,
    ) -> Option<Self> {
        let joint_z = b4.is_none();
        let t_cnt = s.tables.len();
        let k = l.k;
        if t_cnt == 0
            || l.n.len() != t_cnt
            || l.n.contains(&0)
            || !k.is_power_of_two()
            || k > 1024
            || b4.is_some_and(|shapes| shapes.len() != t_cnt)
        {
            return None;
        }
        let log_k = k.ilog2() as usize;
        let non_linear = protocol::non_linear(s);
        let uniform_chain = if s.has_uniform_columns() {
            let min_n = *l.n.iter().min()?;
            let chain = min_n.min(k);
            // Enforce equality across every active row of every table inside a single
            // panel (`nt <= k` and identical active span `0..chain`), independent of `k`.
            if !l.n.iter().all(|&nt| nt <= k && nt == chain) {
                return None;
            }
            if chain >= 2 {
                chain
            } else {
                0
            }
        } else {
            0
        };

        let mut p_cnt = Vec::with_capacity(t_cnt);
        let mut p_pad = Vec::with_capacity(t_cnt);
        let mut w_rings = Vec::with_capacity(t_cnt);
        let mut w_pad_rings = Vec::with_capacity(t_cnt);
        let mut sb_cnt = Vec::with_capacity(t_cnt);
        let mut sb_pad = Vec::with_capacity(t_cnt);
        let mut v_cnt = Vec::with_capacity(t_cnt);
        let mut has_partial = Vec::with_capacity(t_cnt);

        let mut max_p_pad = 1usize;
        let mut max_v_pad = 1usize;
        let mut max_w_pad = 64usize;
        let mut cone_weight = 0u128;

        for (t, spec) in s.tables.iter().enumerate() {
            if spec.constraints.iter().any(|g| !g.folded_headroom_ok(k)) {
                return None;
            }
            let nt = l.n[t];
            let pc = nt.div_ceil(k);
            let pp = pc.checked_next_power_of_two()?;
            let wr = (spec.num_wires as usize).div_ceil(PM60_D);
            let wpr = wr.next_power_of_two();
            let sbc = wr.div_ceil(S1_BLOCK);
            let sbp = sbc.next_power_of_two();
            let part = nt % k != 0;
            let vc = table_v_count(spec, part);
            cone_weight = cone_weight
                .checked_add(table_cone_weight(spec, part)?.checked_mul(pc as u128)?)?;
            max_p_pad = max_p_pad.max(pp);
            max_v_pad = max_v_pad.max(vc.checked_next_power_of_two()?);
            max_w_pad = max_w_pad.max(wpr.checked_mul(PM60_D)?);
            p_cnt.push(pc);
            p_pad.push(pp);
            w_rings.push(wr);
            w_pad_rings.push(wpr);
            sb_cnt.push(sbc);
            sb_pad.push(sbp);
            v_cnt.push(vc);
            has_partial.push(part);
        }

        let t_bits = t_cnt.next_power_of_two().ilog2() as usize;
        let p_bits = max_p_pad.ilog2() as usize;
        let v_bits = max_v_pad.ilog2() as usize;
        let w_bits_max = max_w_pad.ilog2() as usize;
        let log_j = t_bits + p_bits + w_bits_max;
        // Each Boolean coordinate contributes at most one to an entry, and
        // a cone row of L1 norm l at most l * l. With the diagonal sum the
        // total stays below P60 / 2, so neither identity wraps.
        // The uniform-column test additionally sums K-1 adjacent distances.
        let gram_rows = l.gram_rows(s)?;
        if log_j > crate::tensor_bin1::MAX_LOG_J
            || gram_rows >= P60 / 2
            || cone_weight >= u128::from(P60 / 2)
            || gram_rows.checked_mul(uniform_chain.saturating_sub(1) as u64)? >= P60
        {
            return None;
        }

        // Pack adjacent panels into unused key columns of narrow tables.
        let c_pack: Vec<_> = (0..t_cnt)
            .map(|t| (S1_BLOCK / w_pad_rings[t]).max(1).min(p_pad[t]))
            .collect();
        let (c_pack, c_lens) = if let Some(shapes) = b4 {
            for (t, shape) in shapes.iter().enumerate() {
                if shape.table != t
                    || shape.width != s.tables[t].num_wires as usize
                    || !shape.pack.is_power_of_two()
                    || shape.pack > p_pad[t]
                    || shape.groups != p_pad[t] / shape.pack
                {
                    return None;
                }
            }
            (
                shapes.iter().map(|s| s.pack).collect(),
                shapes.iter().map(|s| s.c_len).collect::<Vec<_>>(),
            )
        } else {
            let lens = (0..t_cnt)
                .map(|t| {
                    (S1_GAMMA * k)
                        .checked_mul(p_pad[t] / c_pack[t])?
                        .checked_mul(sb_pad[t])
                })
                .collect::<Option<Vec<_>>>()?;
            (c_pack, lens)
        };
        // On wasm32 even valid 36-bit addresses need not have a physical
        // ring layout representable by usize. Each aligned segment uses
        // at most its next power of two since pack_aligned sorts by size.
        let checked_pack = |lens: &[usize]| {
            lens.iter().try_fold(0usize, |n, &len| {
                n.checked_add(len.checked_next_power_of_two()?)
            })?;
            let (segs, size) = pack_aligned(lens);
            size.checked_next_power_of_two()?;
            Some((segs, size))
        };
        let (c_segs, c_total) = checked_pack(&c_lens)?;

        // Link pads are fixed by the first root. The Gram pads need
        // only be fixed before the Gram challenges.
        if ports > 0 && (!non_linear || b4.is_some()) {
            return None;
        }
        let link_pads = if non_linear {
            protocol::pad_count(s, l)?.checked_add(ports)?
        } else {
            0
        };
        let link_base = c_total;
        let c_total = c_total.checked_add(PadCodec::WIDE.rings(link_pads))?;
        let gram_pads = 7 + 2 * (v_bits + p_bits + t_bits);
        let y_stride_rings = Y_COLUMN_RINGS * k;
        let g_entries = k * (k + 1) / 2;
        let g_stride_rings = g_entries.div_ceil(PM60_D).next_power_of_two();
        let ygz_lens = [
            2 * y_stride_rings,
            G_DIGITS * g_stride_rings,
            PadCodec::WIDE.rings(gram_pads),
        ];
        let (ygz_segs, ygz_total) = pack_aligned(&ygz_lens);

        // A binary row times Alpha has magnitude at most 127*k. B4
        // uses a single response digit checked with the rest of W0.
        let z_digits = if k <= 128 || b4.is_some() { 1 } else { 2 };
        let (z_segs, z_total) = if let Some(shapes) = b4 {
            (shapes.iter().map(|s| s.z).collect(), shapes[0].total)
        } else {
            let z_lens: Vec<usize> = (0..t_cnt)
                .map(|t| {
                    (z_digits * TAU)
                        .checked_mul(p_pad[t])?
                        .checked_mul(w_pad_rings[t])
                })
                .collect::<Option<_>>()?;
            checked_pack(&z_lens)?
        };

        // Each separately committed tree contributes 24 low-digit rings.
        let blinded = |n| {
            let mut levels = aligned_tree_levels(n);
            levels.last_mut().unwrap().0 += layers::TREE_BLIND;
            levels
        };
        let c_lvls = blinded(c_total);
        let ygz_lvls = blinded(ygz_total);
        // No challenge separates the Z and W0 commitments. W0 can bind
        // the Z input directly, with no auxiliary tree or low digits.
        let mut z_lvls = if joint_z {
            aligned_tree_levels(z_total)
        } else {
            blinded(z_total)
        };
        if joint_z {
            z_lvls.truncate(1);
        }
        let mut w0_lens = Vec::with_capacity(c_lvls.len() + ygz_lvls.len() + z_lvls.len() + 3);
        for &(len, _, _, _) in c_lvls.iter().chain(&ygz_lvls).chain(&z_lvls) {
            w0_lens.push(len);
        }
        w0_lens.extend_from_slice(&[
            PCS_ULO_RINGS,
            PCS_ULO_RINGS,
            if joint_z { 0 } else { PCS_ULO_RINGS },
        ]);
        let (w0_segs, w0_total) = checked_pack(&w0_lens)?;
        if w0_total > crate::pcs::MAX_LAYER_RINGS {
            return None;
        }
        let mut off = 0;
        let mut take_lvls = |lvls: Vec<(usize, usize, usize, usize)>| {
            let out: Vec<_> = lvls
                .into_iter()
                .enumerate()
                .map(|(i, (len, rb, _, mp))| (w0_segs[off + i], len, rb, mp))
                .collect();
            off += out.len();
            out
        };
        let w0_c_levels = take_lvls(c_lvls);
        let w0_ygz_levels = take_lvls(ygz_lvls);
        let w0_z_levels = take_lvls(z_lvls);
        let w0_c_ulo = w0_segs[off];
        let w0_ygz_ulo = w0_segs[off + 1];
        let w0_z_ulo = w0_segs[off + 2];

        Some(Self {
            k,
            log_k,
            n: l.n.clone(),
            p_cnt,
            p_pad,
            w_rings,
            w_pad_rings,
            sb_cnt,
            sb_pad,
            v_cnt,
            has_partial,
            t_bits,
            p_bits,
            v_bits,
            w_bits_max,
            log_j,
            non_linear,
            uniform_chain,
            c_pack,
            c_segs,
            c_total,
            link_pads,
            link_base,
            y_seg: ygz_segs[0],
            y_stride_rings,
            g_seg: ygz_segs[1],
            g_stride_rings,
            mask_seg: ygz_segs[2],
            ygz_total,
            z_digits,
            z_segs,
            z_total,
            w0_c_levels,
            w0_ygz_levels,
            w0_z_levels,
            w0_c_ulo,
            w0_ygz_ulo,
            w0_z_ulo,
            w0_total,
        })
    }
}

/// Transpose the cone weights through one table.
/// Output `wire_w[0..num_wires]` holds `\sum_{v} eq_v[v] * L_{V, v, w}` in `O(|TableSpec|)`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn transpose_v_spec(spec: &TableSpec, has_partial: bool, eq_v: &[E4]) -> Vec<E4> {
    let nw = spec.num_wires as usize;
    let mut w = vec![E4::ZERO; nw];
    let mut pos = 0usize;
    for i in 0..nw {
        let e = eq_v[pos];
        pos += 1;
        w[i] = w[i].add(e);
        if has_partial {
            let e2 = eq_v[pos];
            pos += 1;
            w[1] = w[1].add(e2);
            w[i] = w[i].sub(e2);
        }
    }
    for g in &spec.constraints {
        if g.is_linear() {
            continue;
        }
        if let Some(product) = g.bilinear() {
            for form in product.cone_forms() {
                for (ix, k) in form {
                    add_scaled_i64(&mut w[ix as usize], eq_v[pos], k);
                }
                pos += 1;
            }
            continue;
        }
        let ef = eq_v[pos];
        pos += 1;
        if let Some((a, b)) = g.mul_pair {
            let e2 = eq_v[pos];
            pos += 1;
            let coeff_f = ef.sub(e2.add(e2));
            for (ix, k) in g.coefficients() {
                add_scaled_i64(&mut w[ix as usize], coeff_f, k);
            }
            w[a as usize] = w[a as usize].add(e2);
            w[b as usize] = w[b as usize].add(e2);
        } else {
            for (ix, k) in g.coefficients() {
                add_scaled_i64(&mut w[ix as usize], ef, k);
            }
        }
    }
    w
}

/// Evaluate the multilinear extension of `x < total_rows` over `E4`.
pub fn lt_prefix_e4(total_rows: usize, r: &[E4]) -> E4 {
    if r.len() < usize::BITS as usize && total_rows >= 1usize << r.len() {
        return E4::ONE;
    }
    let mut lt = E4::ZERO;
    for (i, &x) in r.iter().enumerate() {
        lt = if i < usize::BITS as usize && (total_rows >> i) & 1 != 0 {
            E4::ONE.sub(x).add(x.mul(lt))
        } else {
            E4::ONE.sub(x).mul(lt)
        };
    }
    lt
}

// A narrower table uses only the zero extension of each panel index.
fn panel_dot(wide: &[E4], local: &[E4], count: usize) -> E4 {
    let (shared, high) = wide.split_at(local.len());
    crate::range::eq_prefix(shared, local, count).mul(lt_prefix_e4(1, high))
}

// In the final partial pack, only the first count % pack lanes are present.
pub(crate) fn packed_panel_weights(
    groups: &[E4],
    panels: &[E4],
    pack: usize,
    count: usize,
) -> Vec<E4> {
    let (lane_bits, group_bits) = panels.split_at(pack.ilog2() as usize);
    let full = count / pack;
    let rem = count % pack;
    let complete = crate::range::eq_prefix(groups, group_bits, full);
    let with_tail = if rem == 0 {
        complete
    } else {
        crate::range::eq_prefix(groups, group_bits, full + 1)
    };
    let mut weights = eq_e4(lane_bits);
    for (lane, w) in weights.iter_mut().enumerate() {
        *w = w.mul(if lane < rem { with_tail } else { complete });
    }
    weights
}

#[cfg(test)]
#[test]
fn panel_weights_match_dense_tables() {
    let mut tr = Transcript::cascade();
    let wide = draw_e4_vec(&mut tr, b"wide", 7);
    let panels = draw_e4_vec(&mut tr, b"panels", 6);
    let groups = draw_e4_vec(&mut tr, b"groups", 6);
    let wide_eq = eq_e4(&wide);
    for bits in 0..=panels.len() {
        let local = &panels[..bits];
        let eq = eq_e4(local);
        for count in 1..=eq.len() {
            assert_eq!(
                panel_dot(&wide, local, count),
                e4_dot(&wide_eq[..count], &eq[..count])
            );
            for low in 0..=bits {
                let pack = 1 << low;
                let point = &groups[..bits - low];
                let group_eq = eq_e4(point);
                let mut expected = vec![E4::ZERO; pack];
                for i in 0..count {
                    expected[i % pack] = expected[i % pack].add(eq[i].mul(group_eq[i / pack]));
                }
                assert_eq!(packed_panel_weights(point, local, pack, count), expected);
            }
        }
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn alpha_mix(alpha: &[[i16; TAU]], beta: &[E4; TAU]) -> Vec<E4> {
    // Even a full i16 multiplier gives |sum| < TAU * 2^47 per half.
    // A fixed positive multiple of P60 covers all negative lifts.
    const _: () = assert!(TAU <= 32);
    let halves = beta.map(|v| [v.0.map(|x| x as u32), v.0.map(|x| (x >> 32) as u32)]);
    alpha
        .iter()
        .map(|row| {
            let mut sums = [[0i64; 4]; 2];
            for (&c, b) in row.iter().zip(&halves) {
                for j in 0..2 {
                    for i in 0..4 {
                        sums[j][i] += i64::from(b[j][i]) * i64::from(c);
                    }
                }
            }
            E4(core::array::from_fn(|i| {
                let x = i128::from(sums[0][i]) + (i128::from(sums[1][i]) << 32);
                red128_p60((x + (i128::from(P60) << 20)) as u128)
            }))
        })
        .collect()
}

#[test]
fn cone_rows_count_their_l1_norm() {
    use spliff_core::srel::SparseRow;
    let relation = |rows: Vec<SparseRow>| SrelBundle {
        name: "cone".into(),
        tables: vec![TableSpec {
            name: "t".into(),
            num_wires: 64,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: Vec::new(),
            constraints: rows,
            forward_schedule: Vec::new(),
        }],
        shout_roms: Vec::new(),
        twist_memories: Vec::new(),
        hotwire: None,
    };
    let weight = |rows, partial| table_cone_weight(&relation(rows).tables[0], partial);
    assert_eq!(weight(vec![], false), Some(128));
    assert_eq!(weight(vec![], true), Some(256));
    assert_eq!(weight(vec![SparseRow::linear(vec![(2, 1), (3, -1)])], false), Some(128));
    // |1| + |2| + |-3| = 6, and 6 * 6 + 6 = 42.
    let bit = SparseRow::affine_bit(vec![(2, 1), (3, 2), (4, -3)]);
    assert_eq!(weight(vec![bit], false), Some(128 + 42));

    // One affine bit of L1 norm 2^14 * 127 adds about 2^42 per panel. The
    // table is admitted exactly while its panels keep the sum below
    // P60 / 2. Without the row every size here is admitted.
    let wide = SparseRow::affine_bit((0..1 << 14).map(|i| (2 + i % 62, 127)).collect());
    let panels = |rows: Vec<SparseRow>, n: usize| {
        let s = relation(rows);
        let l = Layout::new(&s, vec![n], b"cone")?;
        FoldedLayout::new(&s, &l).map(|_| n.div_ceil(l.k) as u128)
    };
    let per_panel = weight(vec![wide.clone()], false).unwrap();
    let mut seen = [false; 2];
    for log in 10..=29 {
        let count = panels(vec![], 1 << log).unwrap();
        let fits = per_panel * count < u128::from(P60 / 2);
        assert_eq!(panels(vec![wide.clone()], 1 << log).is_some(), fits, "2^{log} rows");
        seen[usize::from(fits)] = true;
    }
    assert_eq!(seen, [true; 2]);
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn eval_z_planes(digits: usize, r_plane: &[E4], tau_w: &[E4; TAU]) -> E4 {
    // Planes are ordered [response, digit]. Only a split response
    // has a low bit selecting the high base-181 digit.
    let (digit, response) = r_plane.split_at(digits - 1);
    let weight = e4_dot(&eq_e4(response)[..TAU], tau_w);
    if let Some(&x) = digit.first() {
        weight.mul(E4::ONE.sub(x).add(x.scale(Z_BASE)))
    } else {
        weight
    }
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn ring_dot(v: &[E4], eq_r: &[E4], eq_c: &[E4; PM60_D]) -> E4 {
    E4::sum_products(v.chunks(PM60_D).zip(eq_r).filter_map(|(chunk, &er)| {
        if chunk.iter().all(|&x| x == E4::ZERO) {
            return None;
        }
        Some((e4_dot(chunk, eq_c), er))
    }))
}

// The coefficient weights are themselves an equality polynomial. Build
// overlapping windows of length 1, 2, ..., 64 by binding one bit per level.
// This shares the work for the two ragged ends of each triangular row as
// well as the full rings. No division by a challenge is required.
fn gram_dot(l: &[E4], m: &[E4], diag: E4, rings: &[E4], point: &[E4; 6]) -> E4 {
    let mut windows = vec![l.iter().copied().zip(m.iter().copied()).collect::<Vec<_>>()];
    let mut suffix = Vec::new();
    for (j, &r) in point.iter().enumerate() {
        suffix.push(eq_e4(&point[j..]));
        let prev = &windows[j];
        let half = 1 << j;
        if prev.len() <= half {
            break;
        }
        let next = prev
            .iter()
            .zip(&prev[half..])
            .map(|(&(x, y), &(u, v))| (x.add(r.mul(u.sub(x))), y.add(r.mul(v.sub(y)))))
            .collect();
        windows.push(next);
    }

    let mut total = E4Products::default();
    for a in 0..l.len() {
        let start = a * (a + 1) / 2;
        let mut b = 0;
        let mut left = E4Products::default();
        let mut right = E4Products::default();
        while b < a {
            let i = start + b;
            // Largest aligned interval within both this ring and b < a.
            let j = i.trailing_zeros().min((a - b).ilog2()).min(6) as usize;
            let mut w = rings[i / PM60_D];
            if j < 6 {
                w = w.mul(suffix[j][(i % PM60_D) >> j]);
            }
            let (x, y) = windows[j][b];
            left.push(w, x);
            right.push(w, y);
            b += 1 << j;
        }
        let i = start + a;
        let d = rings[i / PM60_D].mul(suffix[0][i % PM60_D]);
        right.push(d, m[a].sub(diag));
        total.push(l[a], right.finish());
        total.push(m[a], left.finish());
    }
    total.finish()
}

#[test]
fn gram_projection_matches_packed_triangle() {
    let mut tr = Transcript::cascade();
    let diag = tr.draw_e4(b"diag");
    let point = core::array::from_fn(|_| tr.draw_e4(b"coeff"));
    let coeff = eq_e4(&point).try_into().unwrap();
    for k in [1, 16, 64, 128, 256, 1024] {
        let l = draw_e4_vec(&mut tr, b"l", k);
        let m = draw_e4_vec(&mut tr, b"m", k);
        let rings = draw_e4_vec(&mut tr, b"ring", (k * (k + 1) / 2).div_ceil(PM60_D));
        let mut dense = Vec::new();
        for a in 0..k {
            for b in 0..a {
                dense.push(l[a].mul(m[b]).add(m[a].mul(l[b])));
            }
            dense.push(l[a].mul(m[a]).sub(diag.mul(l[a])));
        }
        assert_eq!(e4_sum(&dense), e4_sum(&l).mul(e4_sum(&m).sub(diag)));
        assert_eq!(
            gram_dot(&l, &m, diag, &rings, &point),
            ring_dot(&dense, &rings, &coeff)
        );
    }
}

#[test]
fn folded_plane_weights_match_dense_padding() {
    let mut tr = Transcript::cascade();
    let tau = core::array::from_fn(|_| tr.draw_e4(b"tau"));
    for digits in [1usize, 2] {
        let n = (digits * TAU).next_power_of_two();
        let point = draw_e4_vec(&mut tr, b"z", n.ilog2() as usize);
        let mut dense = vec![E4::ZERO; n];
        for (dst, w) in dense.chunks_exact_mut(digits).zip(tau) {
            dst[0] = w;
            if digits == 2 {
                dst[1] = w.scale(Z_BASE);
            }
        }
        assert_eq!(
            eval_z_planes(digits, &point, &tau),
            e4_dot(&dense, &eq_e4(&point))
        );
    }

    let mut eta = draw_e4_vec(&mut tr, b"eta", BIN1_R);
    let width = Y_COLUMN_RINGS * PM60_D;
    let point = draw_e4_vec(&mut tr, b"y", width.ilog2() as usize);
    let (coeff, rings) = point.split_at(PM60_D.ilog2() as usize);
    let value = ring_dot(&eta, &eq_e4(rings), &eq_e4(coeff).try_into().unwrap());
    eta.resize(width, E4::ZERO);
    assert_eq!(value, e4_dot(&eta, &eq_e4(&point)));
}

pub(crate) mod columns;

/// Build the per-table linear-port wire weights `(wire_w[0..nw], rhs_e4)` for `(V8)` at random
/// panel point `r_p`, equation mixer `gamma_lin`, and `tau`-mixer `beta_lin`!
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn linear_port_table(
    spec: &TableSpec,
    l: &Layout,
    t: usize,
    public_bit_off: usize,
    statement: &[u8],
    alpha: &[[i16; TAU]],
    r_p: &[E4],
    gamma_lin: E4,
    beta_lin: &[E4; TAU],
) -> (Vec<E4>, E4) {
    linear_ports(
        spec,
        l,
        t,
        public_bit_off,
        statement,
        &alpha_mix(alpha, beta_lin),
        r_p,
        gamma_lin,
        None,
    )
}

// Each byte selects one canonical element. Sixteen residues fit in a u64
// when the accumulator starts at zero. Fold each group separately, then
// combine the lazy residues before the final canonical reduction.
#[inline(always)]
fn byte_dot(bytes: &[u8], tables: &[[E4; 256]]) -> E4 {
    #[inline(always)]
    fn group(bytes: &[u8], tables: &[[E4; 256]]) -> [u64; 4] {
        let mut sum = [0; 4];
        for (&byte, table) in bytes.iter().zip(tables) {
            let v = table[byte as usize].0;
            for i in 0..4 {
                sum[i] += v[i];
            }
        }
        sum
    }
    #[inline(always)]
    fn fold(x: u64) -> u64 {
        (x & ((1 << 60) - 1)) + (x >> 60) * 399
    }
    let (blocks, tail) = bytes.as_chunks::<16>();
    let (lookup, rest) = tables.as_chunks::<16>();
    let mut sum = [0; 4];
    for (b, tab) in blocks.iter().zip(lookup) {
        let v = group(b, tab);
        for i in 0..4 {
            sum[i] = fold(sum[i]) + fold(v[i]);
        }
    }
    let v = group(tail, rest);
    E4(core::array::from_fn(|i| canon60(fold(sum[i] + fold(v[i])))))
}

#[test]
fn byte_groups_and_signed_alpha_match_field_arithmetic() {
    let mut tr = Transcript::cascade();
    let mut tables = vec![[E4([P60 - 1; 4]); 256]; 65];
    for (i, table) in tables.iter_mut().enumerate() {
        table[i] = tr.draw_e4(b"table");
    }
    for n in [1, 15, 16, 17, 31, 32, 63, 64, 65] {
        for bytes in [vec![255; n], (0..n as u8).collect()] {
            let expected = bytes
                .iter()
                .zip(&tables)
                .fold(E4::ZERO, |v, (&x, tab)| v.add(tab[x as usize]));
            assert_eq!(byte_dot(&bytes, &tables[..n]), expected);
        }
    }
    let beta = core::array::from_fn(|_| tr.draw_e4(b"beta"));
    let alpha = [
        [i16::MIN; TAU],
        [i16::MAX; TAU],
        [0; TAU],
        crate::links::fold::alpha(&mut tr, 1)[0],
    ];
    for (a, got) in alpha.iter().zip(alpha_mix(&alpha, &beta)) {
        let expected = a.iter().zip(beta).fold(E4::ZERO, |v, (&k, b)| {
            v.add(b.scale(signed60(i128::from(k))))
        });
        assert_eq!(got, expected);
    }
}

fn linear_ports(
    spec: &TableSpec,
    l: &Layout,
    t: usize,
    public_bit_off: usize,
    statement: &[u8],
    ab: &[E4],
    r_p: &[E4],
    gamma_lin: E4,
    columns: Option<&columns::FoldedTablePlan>,
) -> (Vec<E4>, E4) {
    let nw = spec.num_wires as usize;
    let pt = spec.public_ties as usize;
    let nt = l.n[t];
    let k = l.k;
    let p_cnt = nt.div_ceil(k);

    let mut w = vec![E4::ZERO; nw];
    let mut rhs = E4::ZERO;
    let mut gp = E4::ONE;

    // Eq 0: wire 0 = 0
    w[0] = w[0].add(gp);
    gp = gp.mul(gamma_lin);

    // Eq 1: wire 1 = sum_{a < live(p)} Alpha[a, j]
    w[1] = w[1].add(gp);
    let full = nt / k;
    let mut active_rhs = lt_prefix_e4(full, r_p).mul(e4_sum(ab));
    if nt % k != 0 {
        active_rhs = active_rhs.add(crate::pcs::eq_bits_e4(r_p, full).mul(e4_sum(&ab[..nt % k])));
    }
    rhs = rhs.add(gp.mul(active_rhs));
    gp = gp.mul(gamma_lin);

    // Eq 2..2+pt: public ties `Z[p, 2+i] = sum_{a} pub[p*k + a, i] * Alpha[a]`
    if pt > 0 {
        let _span = crate::profile::Span::new("public_ties");
        let eq_p = eq_e4(r_p);
        for weight in &mut w[2..2 + pt] {
            *weight = gp;
            gp = gp.mul(gamma_lin);
        }
        let pw = &w[2..2 + pt];
        // Amortize the 256-entry tables only over sufficiently tall rows.
        let mut pub_rhs = E4::ZERO;
        if nt >= 64 && public_bit_off % 8 == 0 && pt % 8 == 0 {
            let n_bytes = pt / 8;
            let base_byte = public_bit_off / 8;
            let mut btab = vec![[E4::ZERO; 256]; n_bytes];
            for b in 0..n_bytes {
                for bit in 0..8 {
                    let wb = pw[8 * b + bit];
                    let step = 1usize << bit;
                    for m in 0..step {
                        btab[b][m + step] = btab[b][m].add(wb);
                    }
                }
            }
            let eval_panel = |p: usize| -> E4 {
                let live = (nt - p * k).min(k);
                let start = base_byte + p * k * n_bytes;
                let rows = statement[start..start + live * n_bytes].chunks_exact(n_bytes);
                let acc = E4::sum_products(
                    rows.zip(ab)
                        .map(|(bytes, &weight)| (byte_dot(bytes, &btab), weight)),
                );
                eq_p[p].mul(acc)
            };
            #[cfg(all(feature = "std", not(target_family = "wasm")))]
            {
                use rayon::prelude::*;
                if p_cnt >= 16 && rayon::current_num_threads() > 1 {
                    pub_rhs = (0..p_cnt)
                        .into_par_iter()
                        .map(eval_panel)
                        .reduce(|| E4::ZERO, E4::add);
                } else {
                    for p in 0..p_cnt {
                        pub_rhs = pub_rhs.add(eval_panel(p));
                    }
                }
            }
            #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
            for p in 0..p_cnt {
                pub_rhs = pub_rhs.add(eval_panel(p));
            }
        } else {
            for p in 0..p_cnt {
                let live = (nt - p * k).min(k);
                let ep = eq_p[p];
                let mut panel_acc = E4::ZERO;
                for a in 0..live {
                    let u = p * k + a;
                    let mut row_dot = E4::ZERO;
                    for i in 0..pt {
                        let bit_idx = public_bit_off + u * pt + i;
                        if (statement[bit_idx / 8] >> (bit_idx % 8)) & 1 != 0 {
                            row_dot = row_dot.add(pw[i]);
                        }
                    }
                    panel_acc = panel_acc.add(ab[a].mul(row_dot));
                }
                pub_rhs = pub_rhs.add(ep.mul(panel_acc));
            }
        }
        rhs = rhs.add(pub_rhs);
    }

    // One-hot chunks: `sum_{v} Z[base + v] - Z[1] = 0`
    for c in &l.chunks[t] {
        let base = c.base_wire as usize;
        for v in 0..(1usize << c.log_width) {
            w[base + v] = w[base + v].add(gp);
        }
        w[1] = w[1].sub(gp);
        gp = gp.mul(gamma_lin);
    }

    // Offset windows: `sum_{v >= limit} Z[base + v] = 0`
    for &(_, c, limit) in l.windows.iter().filter(|x| x.0 == t) {
        let base = c.base_wire as usize;
        for v in limit..(1usize << c.log_width) {
            w[base + v] = w[base + v].add(gp);
        }
        gp = gp.mul(gamma_lin);
    }

    // Linear & weighted `SparseRow` gates:
    if let Some(plan) = columns {
        let _span = crate::profile::Span::new("linear_gates");
        plan.add(&mut w, gp, gamma_lin);
        return (w, rhs);
    }
    for gate in spec.constraints.iter().filter(|g| g.is_linear()) {
        for (ix, coeff) in gate.coefficients() {
            add_scaled_i64(&mut w[ix as usize], gp, coeff);
        }
        gp = gp.mul(gamma_lin);
    }

    (w, rhs)
}

/// Batch the columns of the folded link equality with fresh E4 weights.
pub fn draw_link_weights(tr: &mut Transcript, linked: bool) -> [E4; TAU] {
    let beta = core::array::from_fn(|_| tr.draw_e4(b"folded/link-tau"));
    if !linked {
        // Preserve the unlinked transcript. Its two unused projection
        // draws advanced the digest even when there was no link opening.
        for _ in 0..2 {
            tr.squeeze_digest(b"folded/link-s8");
        }
    }
    beta
}

/// The right side of hᵀ Z β = zᵀ Alpha β, where z contains the K partials.
pub fn link_target(alpha: &[[i16; TAU]], beta: &[E4; TAU], z: &[E4]) -> E4 {
    e4_dot(&alpha_mix(alpha, beta), z)
}

/// The masked initial sum has its own pad, distinct from the Libra
/// constant. The final cubic round hides both factors of the Gram product.
pub fn gram_begin(
    sess: &mut protocol::Session<'_>,
    tr: &mut Transcript,
    start: E4,
    n: usize,
) -> protocol::Reduced {
    let k = sess.alloc();
    let claim = Aff::pad(k, E4::ZERO.sub(E4::ONE)).add_public(start);
    sess.begin(tr, b"folded/gram-sc", claim, n, 2, 3)
}

pub fn gram_finish(
    sess: &mut protocol::Session<'_>,
    tr: &mut Transcript,
    mut st: protocol::Reduced,
    f: E4,
    g: E4,
) -> Option<(Aff, Aff)> {
    let a = sess.alloc();
    let b = sess.alloc();
    let x = sess.extra_product(tr, &mut st, [f, g], [a, b])?;
    let (_, claim) = sess.finish(st)?;
    let (y, f) = sess.blind(tr, x, a, f)?;
    let (z, g) = sess.blind(tr, x, b, g)?;
    sess.oblige(
        tr,
        &claim.add_public(E4::ZERO.sub(E4::ONE.sub(x).mul(y).mul(z))),
    )?;
    Some((f, g))
}

/// Combine the ledger and the three remaining Gram openings. Moving
/// each hidden RHS to the left negates its affine pad coefficients.
pub fn gram_terms(ledger: &Ledger, f: &Aff, g: &Aff, gamma: E4, coin: E4) -> Vec<(u32, E4)> {
    let mut terms: Vec<_> = ledger
        .pads
        .iter()
        .enumerate()
        .map(|(i, &k)| (i as u32, k.mul(coin)))
        .collect();
    terms.extend(f.terms.iter().map(|&(i, k)| (i, E4::ZERO.sub(k))));
    terms.extend(
        g.terms
            .iter()
            .map(|&(i, k)| (i, E4::ZERO.sub(k.mul(gamma)))),
    );
    terms.push((0, gamma.mul(gamma)));
    terms
}

/// Tie all K masked column partials to Z under Alpha and also discharge
/// the link session's independent linear obligations.
pub fn link_terms(
    ledger: &Ledger,
    op: &protocol::Opening,
    alpha: &[[i16; TAU]],
    beta: &[E4; TAU],
    coin: E4,
) -> Vec<(u32, E4)> {
    let mut terms: Vec<_> = ledger
        .pads
        .iter()
        .enumerate()
        .map(|(i, &k)| (i as u32, k.mul(coin)))
        .collect();
    terms.extend(
        alpha_mix(alpha, beta)
            .into_iter()
            .enumerate()
            .map(|(i, k)| ((op.z_pad + i) as u32, k)),
    );
    terms
}

/// Evaluate `\sum_{i=0}^{2^n - 1} gamma^i * eq(r, i) = \prod_{b<n} ((1 - r[b]) + gamma^{2^b} * r[b])` in `O(n)`.
pub fn pow_eq_e4(mut gamma: E4, r: &[E4]) -> E4 {
    let mut acc = E4::ONE;
    for &x in r {
        acc = acc.mul(E4::ONE.sub(x).add(gamma.mul(x)));
        gamma = gamma.mul(gamma);
    }
    acc
}

// Return both the full geometric MLE and its suffix starting at `start`,
// with the exponent reset to zero at the first padded wire. After j bits,
// shift = gamma^(2^j - (start mod 2^j)). No inversions, even at gamma=0.
fn wire_powers(mut gamma: E4, mut start: usize, point: impl Iterator<Item = E4>) -> (E4, E4) {
    let (mut full, mut suffix, mut shift) = (E4::ONE, E4::ONE, gamma);
    for x in point {
        let lo = E4::ONE.sub(x);
        if start & 1 == 0 {
            suffix = lo.mul(suffix).add(x.mul(shift).mul(full));
            shift = shift.mul(gamma);
        } else {
            suffix = x.mul(suffix);
        }
        full = full.mul(lo.add(x.mul(gamma)));
        gamma = gamma.mul(gamma);
        start >>= 1;
    }
    (full, if start == 0 { suffix } else { E4::ZERO })
}

#[test]
fn wire_powers_match_ragged_and_full_panels() {
    let mut tr = Transcript::cascade();
    let mut r = draw_e4_vec(&mut tr, b"point", 8);
    r[4] = E4::ONE;
    r[6] = E4::ZERO;
    let eq = eq_e4(&r);
    for gamma in [E4::ZERO, E4::ONE, tr.draw_e4(b"power")] {
        let mut suffix = E4::ZERO;
        for i in (0..=eq.len()).rev() {
            if i < eq.len() {
                suffix = eq[i].add(gamma.mul(suffix));
            }
            assert_eq!(
                wire_powers(gamma, i, r.iter().copied()),
                (pow_eq_e4(gamma, &r), suffix)
            );
        }
    }
}

/// Build the leaf rows and the adjoint weights used to share the inner
/// matrix product across all terminal ties.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn build_leaf_terminal_factored(
    p: &SpliffProof,
    tr: &mut Transcript,
    leaf: &layers::Leaf,
) -> Option<(Rows, Targets, [[Ring60; PCS_RANK]; TIES], usize)> {
    let s_leaf = leaf.weights.len();
    if !(1..=layers::LEAF_WIDTH).contains(&s_leaf) {
        return None;
    }
    let col_rings = s_leaf + layers::LEAF_LOW_RINGS;
    let bank_len = bank_width(p.profile, 0, false);

    let eta_leaf: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"folded/leaf-eta"));
    let r_u_leaf: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"folded/leaf-u"));
    let u_leaf_vec: [E4; PM60_D] = eq_e4(&r_u_leaf).try_into().unwrap();
    let mixes: [[E4; 2]; TIES] =
        core::array::from_fn(|_| core::array::from_fn(|_| tr.draw_e4(b"folded/leaf-mix")));

    let rhs_b = eval_root_dot(&leaf.root, &eta_leaf, &u_leaf_vec);

    // All three projections use the same eta[k] * u[i].
    let mut adj_v = [[[0; PM60_D]; PCS_RANK]; TIES];
    for (k, &eta) in eta_leaf.iter().enumerate() {
        let weights = u_leaf_vec.map(|u| eta.mul(u));
        for (rows, mix) in adj_v.iter_mut().zip(&mixes) {
            rows[k] = terminal::adjoint_ring(&weights.map(|w| mix[1].dot(w)));
        }
    }

    let mut rows = Rows::default();
    let mut targets = Targets::default();
    for tie in 0..TIES {
        let m = &mixes[tie];
        targets[tie] = add60(m[0].dot(leaf.value), m[1].dot(rhs_b));
        let mut row = vec![[0; PM60_D]; col_rings + bank_len];
        for (dst, w) in row.iter_mut().zip(&leaf.weights) {
            // The public linear form vanishes on the entire blinding bank.
            if w.iter().all(|&v| v == E4::ZERO) {
                continue;
            }
            dst[0] = m[0].dot(w[0]);
            for j in 1..PM60_D {
                dst[PM60_D - j] = sub60(0, m[0].dot(w[j]));
            }
            transform_ring60(dst, false);
        }
        // The low remainder of row k has weight one in A X - L = root.
        for k in 0..PCS_RANK {
            row[s_leaf + k] = adj_v[tie][k].map(|v| sub60(0, v));
        }
        set_tie_mask(&mut row[col_rings..], tie);
        rows[tie] = row;
    }
    Some((rows, targets, adj_v, col_rings))
}

/// Full materialized terminal rows (leaf weights, inner matrix and bank) for the prover.
pub fn build_leaf_terminal_rows(
    pcs_key: &PcsKey,
    p: &SpliffProof,
    tr: &mut Transcript,
    leaf: &layers::Leaf,
) -> Option<(Rows, Targets)> {
    let (mut rows, targets, adj_v, _) = build_leaf_terminal_factored(p, tr, leaf)?;
    for rho in 0..leaf.weights.len() {
        let a_col: [Ring60; PCS_RANK] =
            core::array::from_fn(|k| pcs_key.inner[k * crate::pcs::PCS_BLOCK + rho]);
        for tie in 0..TIES {
            let b_part = inner60(&a_col, &adj_v[tie]);
            let dst = &mut rows[tie][rho];
            for i in 0..PM60_D {
                dst[i] = add60(dst[i], b_part[i]);
            }
        }
    }
    Some((rows, targets))
}

/// Verify a decoded standalone folded receipt (PM60 or B4).
pub fn verify(vk: &crate::VerifierKey, statement: &[u8], p: &SpliffProof) -> Option<()> {
    // This entry point can receive a manually constructed proof. Enforce
    // the same word widths and ordinary profiles as the byte parser.
    if vk.binding.is_some()
        || !matches!(p.columns, 3 | 5)
        || p.profile == crate::TerminalProfile::CoSpliffZk
        || p.root_commitment.len() != p.profile.rank()
        || p.tables.len() > u16::MAX as usize
        || p.sumcheck_rounds.len() > u16::MAX as usize
        || p.cascade_commitments.len() > u16::MAX as usize
        || p.root_commitment.iter().flatten().any(|&x| x >> 42 != 0)
        || p.cascade_commitments.iter().flatten().any(|&x| x >> 32 != 0)
        || p.linear_tie_rings.iter().flatten().any(|&x| x >= P60)
        || p.sumcheck_rounds.iter().any(|(a, b)| {
            a.0.iter().chain(&b.0).any(|&x| x >= P60)
        })
        || p.vk_digest != vk.vk_digest
        || &p.statement_digest != blake3::hash(statement).as_bytes()
    {
        return None;
    }
    verify_inner::<true>(vk, statement, p, None)
}

/// Bound the entire receipt before deriving any panel or PCS dimensions.
pub(crate) const MAX_ACTIVE_ROWS: usize = 1 << 30;

pub(crate) fn single_table_layout(
    s: &SrelBundle,
    active_rows: Vec<usize>,
    stmt: &[u8],
) -> Option<Layout> {
    if s.tables.len() != 1
        || active_rows.len() != 1
        || s.has_link_protocol()
        || !s.shout_roms.is_empty()
        || !s.twist_memories.is_empty()
    {
        return None;
    }
    let spec = &s.tables[0];
    let n0 = active_rows[0];
    let w = spec.num_wires as usize;
    let pt = spec.public_ties as usize;
    if n0 == 0
        || n0 > MAX_ACTIVE_ROWS
        || n0.checked_next_power_of_two().is_none()
        || w < 2
        || pt > w - 2
    {
        return None;
    }
    let row_bits = n0.next_power_of_two().ilog2() as usize;
    let k = 1usize << row_bits.min(7);
    let m = n0.div_ceil(k).checked_mul(w)?;
    let public = n0.checked_mul(pt)?;
    if m.checked_next_power_of_two().is_none() || public.div_ceil(8) > stmt.len() {
        return None;
    }
    crate::relation::check_app_statement(s, &active_rows, public, stmt)?;
    let mut chunks = Vec::new();
    for &c in &spec.onehot_chunks {
        if c.log_width >= 30 || (c.base_wire as usize).checked_add(1 << c.log_width)? > w {
            return None;
        }
        if !chunks.contains(&c) {
            chunks.push(c);
        }
    }
    for g in &spec.constraints {
        if !g.wires_in_range(spec.num_wires) || !g.folded_headroom_ok(k) {
            return None;
        }
    }
    Some(Layout {
        n: active_rows,
        k,
        m,
        offsets: vec![0],
        chunks: vec![chunks],
        total: 0,
        index_bits: 0,
        row_bits,
        windows: Vec::new(),
        shifts: Vec::new(),
    })
}

/// Exact `O(L)` verifier evaluation of the sparse lower-triangular Off-Diagonal Gram chain
/// weights `G[0,0] + G[L-1,L-1] + 2 sum_{a=1}^{L-2} G[a,a] - 2 sum_{a=0}^{L-2} G[a+1,a]`
/// against `(eq_gr, eq0_c)` (`UnifiedProtocol.off_diag_chain_weighted_form`).
fn offdiag_chain_dot(chain_len: usize, eq_gr: &[E4], eq0_c: &[E4; PM60_D]) -> E4 {
    let mut acc = E4::ZERO;
    let two = E4::from_scalar(2);
    let neg_two = E4::from_scalar(P60 - 2);
    for a in 0..chain_len {
        let diag = a * (a + 1) / 2 + a;
        let w = if a == 0 || a + 1 == chain_len {
            E4::ONE
        } else {
            two
        };
        acc = acc.add(w.mul(eq_gr[diag / PM60_D].mul(eq0_c[diag % PM60_D])));
        if a + 1 < chain_len {
            let off = (a + 1) * (a + 2) / 2 + a;
            acc = acc.add(neg_two.mul(eq_gr[off / PM60_D].mul(eq0_c[off % PM60_D])));
        }
    }
    acc
}

/// Current standalone transcript. Both panel widths use the universal CRS.
pub fn folded_domain(wide: bool) -> &'static [u8] {
    if wide {
        b"folded/hiding/v6/k1024"
    } else {
        b"folded/hiding/v6"
    }
}

pub(crate) fn verify_inner<const WITH_LINKS: bool>(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
    summary: Option<&mut terminal::OpeningSummary>,
) -> Option<()> {
    let s = &vk.srel;
    let is_b4 = p.columns == 5;
    if !matches!(p.columns, 3 | 5) || (!WITH_LINKS && s.has_link_protocol()) {
        return None;
    }
    if p.tables.len() != s.tables.len() || p.tables.is_empty() {
        return None;
    }
    let active_rows: Vec<usize> = p
        .tables
        .iter()
        .enumerate()
        .map(|(i, t)| (t.table_idx as usize == i).then(|| usize::try_from(t.active_rows).ok())?)
        .collect::<Option<_>>()?;
    // A table longer than 512 rows distinguishes K=1024 from every
    // smaller power of two. Check all panel counts against the schedule.
    let wide = WITH_LINKS
        && s.has_link_protocol()
        && p.tables.iter().any(|t| {
            t.active_rows > 512 && u64::from(t.num_panels) == t.active_rows.div_ceil(1024)
        });
    verify_schedule::<WITH_LINKS>(vk, statement, p, summary, active_rows, wide, is_b4)
}

/// A validated layout is specific to a relation, active lengths, column
/// family and entry point. No statement bytes or challenges are cached.
pub(crate) struct Schedule {
    layout: Layout,
    folded: FoldedLayout,
    b4: Option<Vec<Shape>>,
    wide: bool,
    with_links: bool,
    public_bits: usize,
    ports: usize,
}

impl Schedule {
    pub(crate) fn new<const WITH_LINKS: bool>(
        s: &SrelBundle,
        rows: Vec<usize>,
        statement: &[u8],
        wide: bool,
        is_b4: bool,
        ports: usize,
    ) -> Option<Self> {
        let (layout, b4) = if is_b4 {
            let (l, shape) = b4_folded::bundle_layout(s, rows, statement, wide)?;
            (l, Some(shape))
        } else if WITH_LINKS {
            (Layout::for_folded(s, rows, statement, wide)?, None)
        } else {
            (single_table_layout(s, rows, statement)?, None)
        };
        let folded = FoldedLayout::with_shapes(s, &layout, b4.as_deref(), ports)?;
        // Layout construction checked these products and their sum.
        let public_bits = s
            .tables
            .iter()
            .zip(&layout.n)
            .map(|(t, &n)| n * t.public_ties as usize)
            .sum();
        Some(Self {
            layout,
            folded,
            b4,
            wide,
            with_links: WITH_LINKS,
            public_bits,
            ports,
        })
    }
}

pub(crate) fn verify_schedule<const WITH_LINKS: bool>(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
    summary: Option<&mut terminal::OpeningSummary>,
    active_rows: Vec<usize>,
    wide: bool,
    is_b4: bool,
) -> Option<()> {
    verify_with_ports::<WITH_LINKS>(vk, statement, p, summary, active_rows, wide, is_b4, None)
}

/// Verify the canonical masked PM60 schedule with application projection
/// ports. The caller reconstructs both the expected lengths and projection.
pub fn verify_projected(
    vk: &crate::VerifierKey,
    statement: &[u8],
    bytes: &[u8],
    profile: crate::TerminalProfile,
    rows: Vec<usize>,
    projection: &dyn protocol::Projection,
) -> Option<()> {
    let p = SpliffProof::from_bytes(bytes)?;
    if p.columns != 3
        || p.profile != profile
        || p.needs_replay()
        || vk.binding.is_some()
        || !vk.masks_transcript(bytes)
        || p.vk_digest != vk.vk_digest
        || p.statement_digest != *blake3::hash(statement).as_bytes()
        || projection.columns() == 0
        || rows.len() != vk.srel.tables.len()
        || rows.len() != p.tables.len()
        || p.tables
            .iter()
            .enumerate()
            .any(|(i, t)| t.table_idx as usize != i || t.active_rows != rows[i] as u64)
    {
        return None;
    }
    // The first root binds the width-specific domain. Older narrow
    // receipts remain readable. Both paths check the same signed ports.
    let verify = |rows, wide| {
        verify_with_ports::<true>(vk, statement, &p, None, rows, wide, false, Some(projection))
    };
    if projection.wide_panels() && verify(rows.clone(), true).is_some() {
        return Some(());
    }
    verify(rows, false)
}

fn verify_with_ports<const WITH_LINKS: bool>(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
    summary: Option<&mut terminal::OpeningSummary>,
    active_rows: Vec<usize>,
    wide: bool,
    is_b4: bool,
    projection: Option<&dyn protocol::Projection>,
) -> Option<()> {
    let ports = projection.map_or(0, |p| p.columns());
    let s = &vk.srel;

    let mut timer = crate::profile::Span::new("schedule");
    let expected_tag = if is_b4 { 5 } else { 3 };
    if p.columns != expected_tag || p.cascade_commitments.len() < 3 * PCS_RANK {
        return None;
    }
    let mut roots = p.cascade_commitments.as_slice();
    let mut cursor = E4Cursor::new(&p.sumcheck_rounds);

    // The column family and panel width determine one transcript.
    let (uc_slice, rest) = roots.split_at_checked(PCS_RANK)?;
    roots = rest;
    let u_c: [Ring60; PCS_RANK] = uc_slice.try_into().ok()?;
    let domain = if is_b4 && wide {
        b4_folded::WIDE_DOMAIN
    } else if is_b4 {
        b4_folded::DOMAIN
    } else {
        folded_domain(wide)
    };
    let mut tr = Transcript::new(&spliff_core::transcript::BEGIN_DOMAIN, &p.vk_digest);
    tr.absorb_bytes(domain, &[p.profile as u8, p.columns]);
    tr.absorb_bytes(b"statement", &p.statement_digest);
    tr.absorb_u64(p.tables.len() as u64);
    for t in &p.tables {
        tr.absorb_u64(t.table_idx as u64);
        tr.absorb_u64(t.active_rows);
    }
    tr.absorb_rings(b"folded/u-c", &u_c);
    let stage1 = tr.squeeze_digest(b"folded/stage1");
    if p.tables.iter().any(|t| t.stage1_digest != stage1) {
        return None;
    }
    // Recheck the statement even on a hit. Build outside the cell since
    // counting link pads can enter Rayon. A different schedule remains
    // valid and is evaluated locally, keeping resident storage bounded.
    let fresh;
    let schedule = if let Some(cached) = s.folded_schedule.get().filter(|c| {
        c.layout.n == active_rows
            && c.ports == ports
            && c.with_links == WITH_LINKS
            && c.wide == wide
            && c.b4.is_some() == is_b4
    }) {
        crate::relation::check_app_statement(s, &active_rows, cached.public_bits, statement)?;
        cached
    } else {
        let plan = Schedule::new::<WITH_LINKS>(s, active_rows, statement, wide, is_b4, ports)?;
        match s.folded_schedule.set(plan) {
            Ok(()) => s.folded_schedule.get()?,
            Err(other) => {
                fresh = other;
                &fresh
            }
        }
    };
    let l = &schedule.layout;
    let fl = &schedule.folded;
    let b4 = schedule.b4.as_ref();
    let joint_z = b4.is_none();
    let z_bits = (fl.z_digits * TAU).next_power_of_two().ilog2() as usize;
    let shape = layers::Shape::new(fl.w0_total, true)?;
    let (opening_roots, opening_words) = shape.opening_counts()?;
    if roots.len() != PCS_RANK * (1 + usize::from(!joint_z)) + opening_roots {
        return None;
    }
    for (i, table) in p.tables.iter().enumerate() {
        if table.pack_rows != 1 || table.num_panels as usize != fl.p_cnt[i] {
            return None;
        }
    }

    timer.next("link");
    // Draw the three-axis tensor before any nonlinear link sumchecks.
    let j_mat = TensorBin1::new(&mut tr, fl.log_j)?;
    let mut link_ledger = Ledger::default();
    let link_op = if WITH_LINKS && fl.non_linear {
        let mut session = protocol::Session::verify(&mut cursor);
        let op = protocol::projected_links(s, l, &mut tr, &mut session, projection)?;
        if session.pads() != fl.link_pads {
            return None;
        }
        link_ledger = session.ledger;
        Some(op)
    } else if fl.non_linear {
        return None;
    } else {
        None
    };

    timer.next("gram_challenges");
    // Bind the joint image before deriving the folding challenges.
    let (uy_slice, rest) = roots.split_at_checked(PCS_RANK)?;
    roots = rest;
    let u_ygz: [Ring60; PCS_RANK] = uy_slice.try_into().ok()?;
    tr.absorb_rings(b"folded/u-ygz", &u_ygz);

    // Only schedules with a separate Z commitment send its root here.
    let alpha = crate::links::fold::alpha(&mut tr, fl.k);
    let mut u_z = [[0; PM60_D]; PCS_RANK];
    if !joint_z {
        let (uz_slice, rest) = roots.split_at_checked(PCS_RANK)?;
        roots = rest;
        u_z.copy_from_slice(uz_slice);
        tr.absorb_rings(b"folded/u-z", &u_z);
    }

    // Bind W0 before the Gram challenges. A short W0 sends leaf images directly.
    let (u_0, rest) = roots.split_at_checked(shape.roots())?;
    roots = rest;
    tr.absorb_rings(b"folded/u-0", u_0);
    // Gram sumcheck in E4.
    let lambda: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-lam"));
    let mu: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-mu"));
    let gamma_diag = tr.draw_e4(b"folded/gram-diag");
    let v_gram_start = cursor.next_e4()?;
    tr.absorb_e4(&v_gram_start);

    let mut gram = protocol::Session::verify(&mut cursor);
    let mut state = gram_begin(&mut gram, &mut tr, v_gram_start, fl.gram_vars());
    for _ in 0..fl.gram_vars() {
        gram.step(&mut tr, &mut state, 2, |_| None)?;
    }
    let r_gram = state.r.clone();
    let (val_f, val_g) = gram_finish(&mut gram, &mut tr, state, E4::ZERO, E4::ZERO)?;
    let gram_ledger = gram.ledger;
    if !cursor.fits_tail(opening_words) {
        return None;
    }
    let r_gv = &r_gram[..fl.v_bits];
    let r_gp = &r_gram[fl.v_bits..fl.v_bits + fl.p_bits];
    let r_gt = &r_gram[fl.v_bits + fl.p_bits..];
    let mut ind_valid = E4::ZERO;
    for t in 0..s.tables.len() {
        let wt = crate::pcs::eq_bits_e4(r_gt, t);
        let wp = lt_prefix_e4(fl.p_cnt[t], r_gp);
        let wv = lt_prefix_e4(fl.v_cnt[t], r_gv);
        ind_valid = ind_valid.add(wt.mul(wp).mul(wv));
    }
    let val_g = val_g.add_public(gamma_diag.mul(ind_valid));

    // Draw the linear, link and tree challenges on W0.
    let r_lin_p: Vec<Vec<E4>> = fl
        .p_pad
        .iter()
        .map(|&pp| draw_e4_vec(&mut tr, b"folded/lin-p", pp.ilog2() as usize))
        .collect();
    let gamma_lin = tr.draw_e4(b"folded/lin-eq");
    let beta_lin: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/lin-tau"));

    let r_c_p: Vec<Vec<E4>> = (0..s.tables.len())
        .map(|t| {
            draw_e4_vec(
                &mut tr,
                b"folded/c-p",
                (fl.p_pad[t] / fl.c_pack[t]).ilog2() as usize,
            )
        })
        .collect();
    let r_c_sb: Vec<Vec<E4>> = fl
        .sb_pad
        .iter()
        .map(|&sp| draw_e4_vec(&mut tr, b"folded/c-sb", sp.ilog2() as usize))
        .collect();
    let eta_c: [E4; S1_RANK] = core::array::from_fn(|_| tr.draw_e4(b"folded/c-eta"));
    let r_c_u: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"folded/c-u"));
    let u_c_vec: [E4; PM60_D] = eq_e4(&r_c_u).try_into().unwrap();
    let beta_c: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/c-tau"));

    let eta_j: Vec<E4> = (0..BIN1_R).map(|_| tr.draw_e4(b"folded/j-eta")).collect();
    let beta_j: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/j-tau"));

    let gamma_pad = tr.draw_e4(b"folded/pad-zero");
    let beta_link = draw_link_weights(&mut tr, link_op.is_some());

    let draw_tree_params = |tr: &mut Transcript, lvls: &[(AlignedSeg, usize, usize, usize)]| {
        lvls.iter()
            .enumerate()
            .map(|(d, &(_, len, rb, mp))| {
                let m_cur = if d + 1 == lvls.len() {
                    1
                } else {
                    len.div_ceil(rb)
                };
                TreeCheckParams::draw_with_u(
                    tr,
                    if d + 1 == lvls.len() { 1 } else { mp },
                    m_cur,
                    u_c_vec,
                )
            })
            .collect::<Vec<_>>()
    };
    let c_tparams = draw_tree_params(&mut tr, &fl.w0_c_levels);
    let ygz_tparams = draw_tree_params(&mut tr, &fl.w0_ygz_levels);
    let z_tparams = if joint_z {
        Vec::new()
    } else {
        draw_tree_params(&mut tr, &fl.w0_z_levels)
    };

    let weights = b4.map(|shapes| {
        shapes
            .iter()
            .map(|shape| b4_folded::Weights::draw(&mut tr, shape.rings()))
            .collect::<Vec<_>>()
    });
    let gamma_0 = tr.draw_e4(b"folded/w0-batch");
    let gram_coin = tr.draw_e4(b"folded/gram-ledger");
    let link_coin = tr.draw_e4(b"folded/link-ledger");
    let gram_pads = gram_terms(&gram_ledger, &val_f, &val_g, gamma_0, gram_coin);
    let mut link_pads = Vec::new();

    timer.next("ports");
    let alpha_lin = alpha_mix(&alpha, &beta_lin);
    let mut lin_wire_w = Vec::with_capacity(s.tables.len());
    let mut lin_rhs = Vec::with_capacity(s.tables.len());
    let mut pub_off = 0usize;
    let plans = s.folded_tables.get_or_init(|| {
        let _span = crate::profile::Span::new("table_plans");
        s.tables
            .iter()
            .map(columns::FoldedTablePlan::prepare)
            .collect()
    });
    for (t, spec) in s.tables.iter().enumerate() {
        let (ww, trhs) = linear_ports(
            spec,
            l,
            t,
            pub_off,
            statement,
            &alpha_lin,
            &r_lin_p[t],
            gamma_lin,
            Some(&plans[t]),
        );
        lin_wire_w.push(ww);
        lin_rhs.push(trhs);
        pub_off += l.n[t] * spec.public_ties as usize;
    }

    let mut target_0 = gram_ledger.rhs.mul(gram_coin);
    let mut g_pow = E4::ONE;

    target_0 = target_0.add(g_pow.mul(val_f.c));
    g_pow = g_pow.mul(gamma_0);
    target_0 = target_0.add(g_pow.mul(val_g.c));
    g_pow = g_pow.mul(gamma_0);

    let alpha_lam = alpha_mix(&alpha, &lambda);
    let alpha_mu = alpha_mix(&alpha, &mu);
    // The symmetric lower triangle sums to the full outer product.
    let g_w_sum = e4_sum(&alpha_lam).mul(e4_sum(&alpha_mu).sub(gamma_diag));
    target_0 = target_0.add(g_pow.mul(v_gram_start.sub(g_w_sum.scale(G_OFFSET))));
    g_pow = g_pow.mul(gamma_0);
    if fl.uniform_chain >= 2 {
        // Eq 2b (Off-Diagonal Gram chain): weights sum to 0 so `G_OFFSET` cancels identically
        // (`off_diag_chain_shift_invariant`) and the honest target is 0 (`0` extra proof bytes).
        g_pow = g_pow.mul(gamma_0);
    }

    for &rhs_t in &lin_rhs {
        target_0 = target_0.add(g_pow.mul(rhs_t));
        g_pow = g_pow.mul(gamma_0);
    }

    let alpha_bc = alpha_mix(&alpha, &beta_c);
    if let Some(shapes) = b4 {
        for _ in shapes {
            g_pow = g_pow.mul(gamma_0);
        }
    } else {
        let off_c_base = e4_sum(&alpha_bc)
            .mul(e4_sum(&eta_c))
            .mul(e4_sum(&u_c_vec))
            .scale(DIGIT_OFFSET);
        for t in 0..s.tables.len() {
            let sp = lt_prefix_e4(fl.c_panels(t), &r_c_p[t]);
            let ssb = lt_prefix_e4(fl.sb_cnt[t], &r_c_sb[t]);
            target_0 = target_0.add(g_pow.mul(sp.mul(ssb).mul(off_c_base)));
            g_pow = g_pow.mul(gamma_0);
        }
    }
    g_pow = g_pow.mul(gamma_0).mul(gamma_0);

    if WITH_LINKS {
        if let Some(op) = &link_op {
            let rhs_link =
                link_target(&alpha, &beta_link, &op.z).add(link_coin.mul(link_ledger.rhs));
            link_pads = link_terms(&link_ledger, op, &alpha, &beta_link, link_coin);
            for (_, k) in &mut link_pads {
                *k = k.mul(g_pow);
            }
            target_0 = target_0.add(g_pow.mul(rhs_link));
            g_pow = g_pow.mul(gamma_0);
        }
    }

    for (lvls, params, root) in [
        (&fl.w0_c_levels, &c_tparams, &u_c),
        (&fl.w0_ygz_levels, &ygz_tparams, &u_ygz),
        (&fl.w0_z_levels, &z_tparams, &u_z),
    ] {
        for (d, tp) in params.iter().enumerate() {
            let root_opt = (d + 1 == lvls.len()).then_some(root);
            target_0 = target_0.add(g_pow.mul(tp.rhs_const(root_opt)));
            g_pow = g_pow.mul(gamma_0);
        }
    }

    // Quadratic sumcheck for the linear functional on W0.
    let w0_vars = layers::vars(fl.w0_total);
    let (r_0, w0_claim) =
        run_e4_sumcheck(&mut tr, &mut cursor, b"folded/w0-sc", w0_vars, target_0)?;

    timer.next("linear");
    // Evaluate the linear form on the combined vector.
    let r0_c: [E4; 6] = r_0[..6].try_into().ok()?;
    let r0_r = &r_0[6..];
    let eq0_c: [E4; PM60_D] = eq_e4(&r0_c).try_into().unwrap();
    let cone = columns::ConePoint::new(r_gv);

    let z0_root_seg = fl.w0_z_levels[0].0;
    let c0_root_seg = fl.w0_c_levels[0].0;
    let y0_root_seg = fl.w0_ygz_levels[0].0;
    let p_z0 = z0_root_seg.prefix_weight(r0_r);
    let p_c0 = c0_root_seg.prefix_weight(r0_r);
    let p_y0 = y0_root_seg.prefix_weight(r0_r);
    let r_z0 = &r0_r[..z0_root_seg.log_align];
    let r_c0 = &r0_r[..c0_root_seg.log_align];
    let r_y0 = &r0_r[..y0_root_seg.log_align];

    let mut l0_eval = E4::ZERO;
    let mut g_pow = E4::ONE;

    let mut w0_batch = PrefixBatch::new();
    let mut v4_col_sum = [E4::ZERO; S1_BLOCK];
    let mut v4_used_cols = 0usize;

    // Eq 0 & Eq 1: Gram `val_f` (`lambda`) and `val_g` (`mu`) on `X_Z`!
    {
        let mut ef_eval = E4::ZERO;
        let mut eg_eval = E4::ZERO;
        if p_z0 != E4::ZERO {
            for (t, spec) in s.tables.iter().enumerate() {
                let zseg = fl.z_segs[t];
                let pt = p_z0.mul(zseg.prefix_weight(r_z0));
                if pt == E4::ZERO {
                    continue;
                }
                let wt = crate::pcs::eq_bits_e4(r_gt, t);
                let lw = fl.w_pad_rings[t].ilog2() as usize;
                let lp = fl.p_pad[t].ilog2() as usize;
                let rt = &r_z0[..zseg.log_align];
                let r_pl = &rt[lw + lp..lw + lp + z_bits];
                let p_dot = panel_dot(r_gp, &rt[lw..lw + lp], fl.p_cnt[t]);
                let mut wire = Vec::with_capacity(6 + lw);
                wire.extend_from_slice(&r0_c);
                wire.extend_from_slice(&rt[..lw]);
                let _span = crate::profile::Span::new("cone_dot");
                let w_dot = plans[t].cone_dot(
                    spec.num_wires as usize,
                    fl.has_partial[t],
                    &cone,
                    &wire,
                    &eq0_c,
                );
                let base = pt.mul(wt).mul(p_dot).mul(w_dot);
                ef_eval = ef_eval.add(base.mul(eval_z_planes(fl.z_digits, r_pl, &lambda)));
                eg_eval = eg_eval.add(base.mul(eval_z_planes(fl.z_digits, r_pl, &mu)));
            }
        }
        l0_eval = l0_eval.add(g_pow.mul(ef_eval));
        g_pow = g_pow.mul(gamma_0);
        l0_eval = l0_eval.add(g_pow.mul(eg_eval));
        g_pow = g_pow.mul(gamma_0);
    }

    timer.next("gram_triangle");
    // Eq 2: Gram start on `G` inside `X_YGZ` (+ Eq 2b Off-Diagonal Gram chain when enabled)
    {
        if p_y0 != E4::ZERO {
            let pg = p_y0.mul(fl.g_seg.prefix_weight(r_y0));
            if pg != E4::ZERO {
                let lg = fl.g_stride_rings.ilog2() as usize;
                let rg = &r_y0[..fl.g_seg.log_align];
                let eq_gr = eq_e4(&rg[..lg]);
                let plane_bits = G_DIGITS.next_power_of_two().ilog2() as usize;
                let digit_w = eval_g_planes(&rg[lg..lg + plane_bits]);
                let g_dot = gram_dot(&alpha_lam, &alpha_mu, gamma_diag, &eq_gr, &r0_c);
                l0_eval = l0_eval.add(g_pow.mul(pg).mul(digit_w).mul(g_dot));
                if fl.uniform_chain >= 2 {
                    let g_off = g_pow.mul(gamma_0);
                    let chain_dot = offdiag_chain_dot(fl.uniform_chain, &eq_gr, &eq0_c);
                    l0_eval = l0_eval.add(g_off.mul(pg).mul(digit_w).mul(chain_dot));
                }
            }
        }
        g_pow = g_pow.mul(gamma_0);
        if fl.uniform_chain >= 2 {
            g_pow = g_pow.mul(gamma_0);
        }
    }

    timer.next("wire_dot");
    // Eq 3..3+T: `(V8)` linear ports on `X_Z`
    for t in 0..s.tables.len() {
        if p_z0 != E4::ZERO {
            let zseg = fl.z_segs[t];
            let pt = p_z0.mul(zseg.prefix_weight(r_z0));
            if pt != E4::ZERO {
                let lw = fl.w_pad_rings[t].ilog2() as usize;
                let lp = fl.p_pad[t].ilog2() as usize;
                let rt = &r_z0[..zseg.log_align];
                let eq_wr = eq_e4(&rt[..lw]);
                let r_pl = &rt[lw + lp..lw + lp + z_bits];
                let p_dot = crate::range::eq_prefix(&r_lin_p[t], &rt[lw..lw + lp], fl.p_cnt[t]);
                let w_dot = ring_dot(&lin_wire_w[t], &eq_wr, &eq0_c);
                l0_eval = l0_eval.add(
                    g_pow
                        .mul(pt)
                        .mul(p_dot)
                        .mul(w_dot)
                        .mul(eval_z_planes(fl.z_digits, r_pl, &beta_lin)),
                );
            }
        }
        g_pow = g_pow.mul(gamma_0);
    }

    timer.next("bridge");
    if let (Some(shapes), Some(weights)) = (b4, &weights) {
        for (shape, weights) in shapes.iter().zip(weights) {
            let bridge = weights.eval(
                vk,
                shape,
                fl,
                &r_c_p[shape.table],
                &alpha_bc,
                &beta_c,
                &u_c_vec,
                &eq0_c,
                r_c0,
                r_z0,
                p_c0,
                p_z0,
            );
            l0_eval = l0_eval.add(g_pow.mul(bridge));
            g_pow = g_pow.mul(gamma_0);
        }
    } else {
        // Add the stage-one key weights to the same batch as the tree equations.
        for t in 0..s.tables.len() {
            let eq_csb = eq_e4(&r_c_sb[t]);
            if p_z0 != E4::ZERO {
                let zseg = fl.z_segs[t];
                let pt = p_z0.mul(zseg.prefix_weight(r_z0));
                if pt != E4::ZERO {
                    let lw = fl.w_pad_rings[t].ilog2() as usize;
                    let lp = fl.p_pad[t].ilog2() as usize;
                    let rt = &r_z0[..zseg.log_align];
                    let eq_wr = eq_e4(&rt[..lw]);
                    let r_pl = &rt[lw + lp..lw + lp + z_bits];
                    let pack = fl.c_pack[t];
                    let scale = g_pow.mul(pt).mul(eval_z_planes(fl.z_digits, r_pl, &beta_c));
                    let panel_weights =
                        packed_panel_weights(&r_c_p[t], &rt[lw..lw + lp], pack, fl.p_cnt[t]);
                    for (lane, panel_dot) in panel_weights.into_iter().enumerate() {
                        let key_off = lane * fl.w_rings[t];
                        for sb in 0..fl.sb_cnt[t] {
                            let start = sb * S1_BLOCK;
                            let cols = (fl.w_rings[t] - start).min(S1_BLOCK);
                            v4_used_cols = v4_used_cols.max(key_off + cols);
                            let ws = scale.mul(panel_dot).mul(eq_csb[sb]);
                            for rho in 0..cols {
                                let dst = &mut v4_col_sum[key_off + rho];
                                *dst = dst.add(ws.mul(eq_wr[start + rho]));
                            }
                        }
                    }
                }
            }
            if p_c0 != E4::ZERO {
                let cseg = fl.c_segs[t];
                let pt = p_c0.mul(cseg.prefix_weight(r_c0));
                if pt != E4::ZERO {
                    let lk = fl.log_k;
                    let lsb = fl.sb_pad[t].ilog2() as usize;
                    let lp = (fl.p_pad[t] / fl.c_pack[t]).ilog2() as usize;
                    let rt = &r_c0[..cseg.log_align];
                    let a_dot = e4_dot(&alpha_bc, &eq_e4(&rt[..lk]));
                    let sb_dot =
                        crate::range::eq_prefix(&r_c_sb[t], &rt[lk..lk + lsb], fl.sb_cnt[t]);
                    let p_dot = crate::range::eq_prefix(
                        &r_c_p[t],
                        &rt[lk + lsb..lk + lsb + lp],
                        fl.c_panels(t),
                    );
                    let pl_dot =
                        digit_plane_dot(&eq_e4(&rt[lk + lsb + lp..lk + lsb + lp + 6]), &eta_c);
                    let c_dot = e4_dot(&u_c_vec, &eq0_c);
                    l0_eval = l0_eval.sub(
                        g_pow
                            .mul(pt)
                            .mul(a_dot)
                            .mul(sb_dot)
                            .mul(p_dot)
                            .mul(pl_dot)
                            .mul(c_dot),
                    );
                }
            }
            g_pow = g_pow.mul(gamma_0);
        }
    }

    timer.next("tensor_links");
    // Eq (V5): `J Z - Y Alpha = 0`
    {
        let mut ev = E4::ZERO;
        if p_z0 != E4::ZERO {
            let mut projections = j_mat.projections();
            for t in 0..s.tables.len() {
                let zseg = fl.z_segs[t];
                let pt = p_z0.mul(zseg.prefix_weight(r_z0));
                if pt == E4::ZERO {
                    continue;
                }
                let lw = fl.w_pad_rings[t].ilog2() as usize;
                let lp = fl.p_pad[t].ilog2() as usize;
                let rt = &r_z0[..zseg.log_align];
                let r_pl = &rt[lw + lp..lw + lp + z_bits];
                let mut r_j = vec![E4::ZERO; fl.log_j];
                r_j[..6].copy_from_slice(&r0_c);
                r_j[6..6 + lw].copy_from_slice(&rt[..lw]);
                r_j[fl.w_bits_max..fl.w_bits_max + lp].copy_from_slice(&rt[lw..lw + lp]);
                for bit in 0..fl.t_bits {
                    if (t >> bit) & 1 != 0 {
                        r_j[fl.w_bits_max + fl.p_bits + bit] = E4::ONE;
                    }
                }
                let j_ev = projections.evaluate(&eta_j, &r_j)?;
                ev = ev.add(pt.mul(j_ev).mul(eval_z_planes(fl.z_digits, r_pl, &beta_j)));
            }
        }
        if p_y0 != E4::ZERO {
            let py = p_y0.mul(fl.y_seg.prefix_weight(r_y0));
            if py != E4::ZERO {
                let log_y_rings = Y_COLUMN_RINGS.ilog2() as usize;
                let ly = fl.y_stride_rings.ilog2() as usize;
                let ry = &r_y0[..fl.y_seg.log_align];
                let eq_k_hi = eq_e4(&ry[..log_y_rings]);
                let eq_a = eq_e4(&ry[log_y_rings..ly]);
                let xd = ry[ly];
                let digit_w = E4::ONE.sub(xd).add(xd.scale(Y_BASE));
                let k_dot = ring_dot(&eta_j, &eq_k_hi, &eq0_c);
                let a_dot = e4_dot(&alpha_mix(&alpha, &beta_j), &eq_a);
                ev = ev.sub(py.mul(digit_w).mul(k_dot).mul(a_dot));
            }
        }
        l0_eval = l0_eval.add(g_pow.mul(ev));
        g_pow = g_pow.mul(gamma_0);
    }

    // Eq (V8-pad): enforce `X_Z == 0` on all padded wires `w >= W_t` and padded panels `p >= p_cnt[t]`!
    {
        if p_z0 != E4::ZERO {
            let mut ev = E4::ZERO;
            for (t, spec) in s.tables.iter().enumerate() {
                let zseg = fl.z_segs[t];
                let pt = p_z0.mul(zseg.prefix_weight(r_z0));
                if pt == E4::ZERO {
                    continue;
                }
                let nw = spec.num_wires as usize;
                let lw = fl.w_pad_rings[t].ilog2() as usize;
                let lp = fl.p_pad[t].ilog2() as usize;
                let rt = &r_z0[..zseg.log_align];
                let panels = &rt[lw..lw + lp];
                let r_pl = &rt[lw + lp..lw + lp + z_bits];

                let p_live = crate::range::eq_prefix(&r_lin_p[t], panels, fl.p_cnt[t]);
                let p_dead = crate::range::eq_points(&r_lin_p[t], panels).sub(p_live);
                let wire = r0_c.iter().chain(&rt[..lw]).copied();
                let (w_all_dot, w_pad_dot) = wire_powers(gamma_pad, nw, wire);
                let term = p_live.mul(w_pad_dot).add(p_dead.mul(w_all_dot));
                ev = ev.add(pt.mul(term).mul(eval_z_planes(fl.z_digits, r_pl, &beta_lin)));
            }
            l0_eval = l0_eval.add(g_pow.mul(ev));
        }
        g_pow = g_pow.mul(gamma_0);
    }

    // Eq (Links): if non_linear
    if WITH_LINKS {
        if let Some(op) = &link_op {
            if p_z0 != E4::ZERO {
                let mut ev = E4::ZERO;
                let low = fl.log_k;
                for (t, ws) in op.weights.iter().enumerate() {
                    let zseg = fl.z_segs[t];
                    let pt = p_z0.mul(zseg.prefix_weight(r_z0));
                    if pt == E4::ZERO {
                        continue;
                    }
                    let lw = fl.w_pad_rings[t].ilog2() as usize;
                    let lp = fl.p_pad[t].ilog2() as usize;
                    let rt = &r_z0[..zseg.log_align];
                    let eq_wr = eq_e4(&rt[..lw]);
                    let r_pl = &rt[lw + lp..lw + lp + z_bits];
                    // Only live panels contribute, including a partial final panel.
                    let panels =
                        b4_folded::eq_dot(&op.r[low..low + lp], &rt[lw..lw + lp], fl.p_cnt[t]);
                    let wires = ring_dot(ws, &eq_wr, &eq0_c);
                    let weight = pt.mul(panels).mul(wires);
                    ev = ev.add(weight.mul(eval_z_planes(fl.z_digits, r_pl, &beta_link)));
                }
                l0_eval = l0_eval.add(g_pow.mul(ev));
            }
            g_pow = g_pow.mul(gamma_0);
        }
    }

    if v4_used_cols > 0 {
        w0_batch.add_extra(v4_used_cols, eta_c, v4_col_sum[..v4_used_cols].to_vec());
    }
    // Tree consistency checks for `X_C`, `X_YGZ`, `X_Z` inside `W_0` (merged with `(V4)` into 1 rank-1 pass!):
    for (lvls, params, ulo_seg) in [
        (&fl.w0_c_levels, &c_tparams, fl.w0_c_ulo),
        (&fl.w0_ygz_levels, &ygz_tparams, fl.w0_ygz_ulo),
        (&fl.w0_z_levels, &z_tparams, fl.w0_z_ulo),
    ] {
        for (d, tp) in params.iter().enumerate() {
            let (seg_cur, len, rb, mp) = lvls[d];
            let seg_next = lvls.get(d + 1).map(|x| x.0);
            let ulo_opt = seg_next.is_none().then_some(ulo_seg);
            let rhs_ev = tp.accumulate_prefix(
                &mut w0_batch,
                g_pow,
                &eq0_c,
                r0_r,
                seg_cur,
                len,
                rb,
                mp,
                seg_next,
                ulo_opt,
            );
            l0_eval = l0_eval.sub(g_pow.mul(rhs_ev));
            g_pow = g_pow.mul(gamma_0);
        }
    }
    timer.next("w0_key");
    let w0_ker = negacyclic_kernel(&eq0_c, &u_c_vec);
    let pcs_key = vk.pcs_key();
    l0_eval = l0_eval.add(pcs_key.eval_prefix_batched(&w0_batch, r0_r, &w0_ker));

    l0_eval = l0_eval
        .add(PadCodec::WIDE.weights_eval(
            &gram_pads,
            y0_root_seg.offset + fl.mask_seg.offset,
            &eq0_c,
            r0_r,
        ))
        .add(PadCodec::WIDE.weights_eval(
            &link_pads,
            c0_root_seg.offset + fl.link_base,
            &eq0_c,
            r0_r,
        ));
    timer.next("layers");
    let leaf = layers::verify(
        pcs_key,
        &mut tr,
        &mut roots,
        &mut cursor,
        shape,
        u_0,
        r_0,
        l0_eval,
        w0_claim,
    )?;
    let s_leaf = leaf.weights.len();
    if s_leaf != fl.terminal_rings() || !roots.is_empty() {
        return None;
    }
    cursor.finish()?;

    timer.next("terminal_setup");
    // Bind the folded transcript into the terminal opening.
    let folded_anchor = tr.squeeze_digest(b"folded/terminal-bind");
    let mut term_tr = terminal::begin(p);
    term_tr.absorb_bytes(b"folded-anchor", &folded_anchor);
    let (linear, rhs, adj_v, _) = build_leaf_terminal_factored(p, &mut term_tr, &leaf)?;
    terminal::check_constants(&p.linear_tie_rings, rhs)?;
    let root: Vec<_> = p
        .root_commitment
        .iter()
        .map(spliff_core::codec::expand_root)
        .collect();
    let extra = terminal::LeafAExtra { vk, adj_v, s_leaf };
    timer.next("terminal");
    terminal::verify_and_summarize(
        vk.terminal_key_for_width(linear[0].len()),
        p,
        term_tr,
        &linear,
        &root,
        &p.linear_tie_rings,
        Some(&extra),
        summary,
    )
}
