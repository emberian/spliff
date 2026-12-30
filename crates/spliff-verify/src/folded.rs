//! Universal Standalone Zero-Replay `SPLF60` Closure (`columns = 3`).
//!
//! Not hiding: the tree roots are deterministic commitments to the witness images and the
//! sumcheck values are unmasked linear combinations of the witness. Only the last opening is
//! masked by the terminal profile. `VerifierKey::masks_transcript` reports this per receipt.
//!
//! Replaces both replay-bound `SPLB60` (`FoldBinding`) and explicit `8.14 MB` `SPLL60` with
//! ONE canonical verifier path inside `VerifierKey::verify(&statement, &proof)`:
//! 1. Stage-1 `PM60` block commitments `C = A_s1 W` (`S1_RANK = 12`, `S1_BLOCK = 512`)
//!    committed under `U_C` before drawing `J`.
//! 2. Exact 3-way All-`Bin1` Tensor `J` (`R = 1024`, `(7/8)^1024 < 2^-197` CLT-free clearing).
//! 3. Optional `Hotwire` / multi-chunk `Shout` / `Twist` link sumchecks reducing to `K` pre-fold `E4` partials.
//! 4. Global positive-cone Gram `G = V^T V` (lower triangle, symmetry by construction) + `Y = J W`
//!    (`|Y| <= 524,800` enforced by 2 balanced base-1024 digits),
//!    committed under `U_YGZ` before drawing `Alpha ∈ [-127, 127]^{K × 18}`.
//! 5. Folded witness `Z = W Alpha` (`|Z| <= 16,380` enforced by 2 balanced base-181 digits -> strict
//!    zero-wrap integer lift `<< P60/2`).
//! 6. Joint tree commitment `u_0` binding the earlier trees and the Z input before the Stage-2
//!    `E4` Gram sumcheck + batched `(V4), (V5), (V8), links`, and tree-consistency checks.
//! 7. Recursive `PM60` PCS folding (`pcs::verify_layers`) down to `W_leaf` (`<= PCS_LEAF_MAX` rings) opened by
//!    the shared 3-tie-ring (`P60^-3 = 2^-180`) Whiteout / SHUTTLE / StatLhlZk terminal.

use crate::{
    b4_folded::{self, Shape},
    links::{
        fold::{Layout, TAU},
        protocol,
    },
    pcs::{
        aligned_tree_levels, digit_plane_dot, draw_e4_vec, e4_dot, e4_sum, eval_root_dot, layers,
        negacyclic_kernel, pack_aligned, run_e4_sumcheck,
        AlignedSeg, E4Cursor,
        PcsKey, PrefixBatch, TreeCheckParams, DIGIT_OFFSET, PCS_DIGITS, PCS_RANK, PCS_ULO_RINGS,
    },
    sumcheck::{bank_width, Rows, Targets, DIGITS, LIMBS, MASK_RINGS},
    tensor_bin1::{eq_e4, TensorBin1, R as BIN1_R},
    terminal,
};
use alloc::{vec, vec::Vec};
use spliff_core::{
    field::*,
    wire::TIES,
    Ring60, SpliffProof, SrelBundle, TableSpec, Transcript, E4,
};

/// Stage-1 block commitment rank shared with the inner PCS key.
pub const S1_RANK: usize = PCS_RANK;
/// Stage-1 block width in `R_60` rings (`512 * 64 = 32,768` bits/block, prefix of `PcsKey` `2048`,
/// fitting canonical `SHA-256` `322` rings & `Keccak` `297` rings in `1` single sub-block!).
pub const S1_BLOCK: usize = 512;
pub const S1_GAMMA: usize = S1_RANK * PCS_DIGITS; // 48 digit rings per block image

pub const Z_BASE: u64 = 181;
pub const Z_HALF: i64 = 90;
pub const Y_BASE: u64 = 1024;
pub const Y_HALF: i64 = 512;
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

    // Segments inside `X_YGZ`
    pub y_seg: AlignedSeg,
    pub y_stride_rings: usize,
    pub g_seg: AlignedSeg,
    pub g_stride_rings: usize,
    pub mask_seg: AlignedSeg,
    pub ygz_total: usize,

    // Segments inside `X_Z`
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

    /// Block equivalents of the W0 digits wider than 12 bits, for the first
    /// fold. Every stage digit and stage tree digit of W0 is 15 bits wide.
    pub fn fold_extra(&self) -> usize {
        layers::wide_extra(self.w0_total)
    }

    /// Data rings of the terminal witness: the fold of the last vector's
    /// columns. Its low remainder adds `layers::LEAF_LOW_RINGS` more. Zero
    /// for a W0 the recursive opening does not support.
    pub fn terminal_rings(&self) -> usize {
        layers::leaf_width(self.w0_total, self.fold_extra()).unwrap_or(0)
    }

    pub fn new(s: &SrelBundle, l: &Layout) -> Option<Self> {
        Self::for_schedule(s, l, None)
    }

    pub fn for_schedule(s: &SrelBundle, l: &Layout, b4: Option<&Shape>) -> Option<Self> {
        let joint_z = b4.is_none();
        let t_cnt = s.tables.len();
        let k = l.k;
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

        for (t, spec) in s.tables.iter().enumerate() {
            if spec.constraints.iter().any(|g| !g.folded_headroom_ok(k)) {
                return None;
            }
            let nt = l.n[t];
            let pc = nt.div_ceil(k);
            let pp = pc.next_power_of_two();
            let wr = (spec.num_wires as usize).div_ceil(PM60_D);
            let wpr = wr.next_power_of_two();
            let sbc = wr.div_ceil(S1_BLOCK);
            let sbp = sbc.next_power_of_two();
            let part = nt % k != 0;
            let vc = table_v_count(spec, part);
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
        // Each Boolean coordinate contributes at most one to an entry.
        // The uniform-column test additionally sums K-1 adjacent distances.
        let gram_rows = l.gram_rows(s)?;
        if log_j > crate::tensor_bin1::MAX_LOG_J
            || gram_rows >= P60 / 2
            || gram_rows.checked_mul(uniform_chain.saturating_sub(1) as u64)? >= P60
        {
            return None;
        }

        // Pack adjacent panels into unused key columns of narrow tables.
        let c_pack: Vec<_> = (0..t_cnt)
            .map(|t| (S1_BLOCK / w_pad_rings[t]).max(1).min(p_pad[t]))
            .collect();
        let c_pack = b4.map_or(c_pack, |shape| vec![shape.pack]);
        let c_lens: Vec<usize> = (0..t_cnt)
            .map(|t| {
                (S1_GAMMA * k)
                    .checked_mul(p_pad[t] / c_pack[t])?
                    .checked_mul(sb_pad[t])
            })
            .collect::<Option<_>>()?;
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
        let (c_segs, c_total) = if let Some(shape) = b4 {
            checked_pack(&[shape.c_len])?
        } else {
            checked_pack(&c_lens)?
        };

        // The E4 partials are bound in the transcript before Alpha.
        // Only Y and G need data in this tree. Keep the mask reservation.
        let y_stride_rings = (BIN1_R / PM60_D) * k; // 16 * k, exact power of two
        let g_entries = k * (k + 1) / 2;
        let g_stride_rings = g_entries.div_ceil(PM60_D).next_power_of_two();
        let ygz_lens = [2 * y_stride_rings, G_DIGITS * g_stride_rings, PCS_DIGITS];
        let (ygz_segs, ygz_total) = pack_aligned(&ygz_lens);

        // Pack `X_Z`: per table `2 * TAU * p_pad[t] * w_pad_rings[t]` rings.
        let z_lens: Vec<usize> = (0..t_cnt)
            .map(|t| (2 * TAU).checked_mul(p_pad[t])?.checked_mul(w_pad_rings[t]))
            .collect::<Option<_>>()?;
        let (z_segs, z_total) = if let Some(shape) = b4 {
            (vec![shape.z], shape.total)
        } else {
            checked_pack(&z_lens)?
        };

        // Pack `W_0`: all tree levels of `X_C`, `X_YGZ`, `X_Z` + 3 `u_lo` segments (`24` rings each).
        let c_lvls = aligned_tree_levels(c_total);
        let ygz_lvls = aligned_tree_levels(ygz_total);
        // No challenge separates the Z and W0 commitments. W0 can bind
        // the Z input directly, with no auxiliary tree or low digits.
        let mut z_lvls = aligned_tree_levels(z_total);
        if joint_z { z_lvls.truncate(1); }
        let mut w0_lens = Vec::with_capacity(c_lvls.len() + ygz_lvls.len() + z_lvls.len() + 3);
        for &(len, _, _, _) in c_lvls.iter().chain(&ygz_lvls).chain(&z_lvls) {
            w0_lens.push(len);
        }
        w0_lens.extend_from_slice(&[PCS_ULO_RINGS, PCS_ULO_RINGS, if joint_z { 0 } else { PCS_ULO_RINGS }]);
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
            y_seg: ygz_segs[0],
            y_stride_rings,
            g_seg: ygz_segs[1],
            g_stride_rings,
            mask_seg: ygz_segs[2],
            ygz_total,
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

/// Exact `E4` transpose of `eq_v[0..v_cnt]` through ONE single instance of `TableSpec`!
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

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn alpha_mix(alpha: &[[i16; TAU]], beta: &[E4; TAU]) -> Vec<E4> {
    let mut out = Vec::with_capacity(alpha.len());
    for row in alpha {
        let mut acc = E4::ZERO;
        for (&c, &b) in row.iter().zip(beta) {
            if c != 0 {
                acc = acc.add(b.scale(signed60(i128::from(c))));
            }
        }
        out.push(acc);
    }
    out
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn eval_z_planes(r_plane: &[E4], tau_w: &[E4; TAU]) -> E4 {
    let eq_pl = eq_e4(r_plane);
    if r_plane.len() == 5 {
        return e4_dot(&eq_pl[..TAU], tau_w);
    }
    let mut acc = E4::ZERO;
    for (j, &tw) in tau_w.iter().enumerate() {
        let dp = eq_pl[2 * j].add(eq_pl[2 * j + 1].scale(Z_BASE));
        acc = acc.add(tw.mul(dp));
    }
    acc
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
fn ring_dot(v: &[E4], eq_r: &[E4], eq_c: &[E4; PM60_D]) -> E4 {
    let mut total = E4::ZERO;
    for (chunk, &er) in v.chunks(PM60_D).zip(eq_r) {
        let mut inner = E4::ZERO;
        for (&val, &ec) in chunk.iter().zip(eq_c) {
            if val != E4::ZERO {
                inner = inner.add(val.mul(ec));
            }
        }
        if inner != E4::ZERO {
            total = total.add(inner.mul(er));
        }
    }
    total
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
        spec, l, t, public_bit_off, statement, alpha, r_p, gamma_lin, beta_lin, None,
    )
}

fn linear_ports(
    spec: &TableSpec,
    l: &Layout,
    t: usize,
    public_bit_off: usize,
    statement: &[u8],
    alpha: &[[i16; TAU]],
    r_p: &[E4],
    gamma_lin: E4,
    beta_lin: &[E4; TAU],
    columns: Option<&columns::Columns>,
) -> (Vec<E4>, E4) {
    let nw = spec.num_wires as usize;
    let pt = spec.public_ties as usize;
    let nt = l.n[t];
    let k = l.k;
    let p_cnt = nt.div_ceil(k);
    let eq_p = eq_e4(r_p);
    let ab = alpha_mix(alpha, beta_lin);

    let mut w = vec![E4::ZERO; nw];
    let mut rhs = E4::ZERO;
    let mut gp = E4::ONE;

    // Eq 0: wire 0 = 0
    w[0] = w[0].add(gp);
    gp = gp.mul(gamma_lin);

    // Eq 1: wire 1 = sum_{a < live(p)} Alpha[a, j]
    w[1] = w[1].add(gp);
    let mut active_rhs = E4::ZERO;
    let full_sum = ab.iter().fold(E4::ZERO, |a, &b| a.add(b));
    for p in 0..p_cnt {
        let live = (nt - p * k).min(k);
        let s = if live == k {
            full_sum
        } else {
            ab[..live].iter().fold(E4::ZERO, |a, &b| a.add(b))
        };
        active_rhs = active_rhs.add(eq_p[p].mul(s));
    }
    rhs = rhs.add(gp.mul(active_rhs));
    gp = gp.mul(gamma_lin);

    // Eq 2..2+pt: public ties `Z[p, 2+i] = sum_{a} pub[p*k + a, i] * Alpha[a]`
    if pt > 0 {
        let mut pw = Vec::with_capacity(pt);
        for i in 0..pt {
            w[2 + i] = w[2 + i].add(gp);
            pw.push(gp);
            gp = gp.mul(gamma_lin);
        }
        // Fast 256-entry byte lookup table when byte-aligned (`public_bit_off % 8 == 0 && pt % 8 == 0`,
        // which holds for SHA-256, BLAKE3, Simon128, Keccak, etc.!).
        let mut pub_rhs = E4::ZERO;
        if public_bit_off % 8 == 0 && pt % 8 == 0 {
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
                let mut panel_acc = E4::ZERO;
                for a in 0..live {
                    let u = p * k + a;
                    let row_bytes =
                        &statement[base_byte + u * n_bytes..base_byte + (u + 1) * n_bytes];
                    // Accumulate in `u64` in chunks of 15 bytes (`15 * P60 < 2^64` -> zero `u128`!).
                    let mut sum = [0u64; 4];
                    let mut b = 0usize;
                    while b < n_bytes {
                        let end = (b + 15).min(n_bytes);
                        let mut acc = [sum[0], sum[1], sum[2], sum[3]];
                        for j in b..end {
                            let e = btab[j][usize::from(row_bytes[j])].0;
                            acc[0] += e[0];
                            acc[1] += e[1];
                            acc[2] += e[2];
                            acc[3] += e[3];
                        }
                        const MASK60: u64 = (1u64 << 60) - 1;
                        for c in 0..4 {
                            sum[c] = canon60((acc[c] & MASK60) + (acc[c] >> 60) * 399);
                        }
                        b = end;
                    }
                    panel_acc = panel_acc.add(ab[a].mul(E4(sum)));
                }
                eq_p[p].mul(panel_acc)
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

/// Evaluate `\sum_{i=0}^{2^n - 1} gamma^i * eq(r, i) = \prod_{b<n} ((1 - r[b]) + gamma^{2^b} * r[b])` in `O(n)`.
pub fn pow_eq_e4(mut gamma: E4, r: &[E4]) -> E4 {
    let mut acc = E4::ONE;
    for &x in r {
        acc = acc.mul(E4::ONE.sub(x).add(gamma.mul(x)));
        gamma = gamma.mul(gamma);
    }
    acc
}

/// Build factored leaf terminal rows (`eq(r_leaf) + bank` ONLY, `0.03 ms`!) plus `adj_v[3][12]`
/// so `terminal::verify_opening_extra` computes `A_inner * v` in `24` contiguous `inner60` calls!
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn build_leaf_terminal_factored(
    p: &SpliffProof,
    tr: &mut Transcript,
    s_leaf: usize,
    u_leaf: &[Ring60; PCS_RANK],
    r_leaf: &[E4],
    val_leaf: E4,
) -> Option<(Rows, Targets, [[Ring60; PCS_RANK]; TIES], usize)> {
    let two = matches!(p.columns, 4 | 6);
    let cols = if two { 2 } else { 1 };
    let total_leaf = s_leaf + layers::LEAF_LOW_RINGS;
    let col_rings = if two && total_leaf > 256 {
        256.max(total_leaf.div_ceil(2))
    } else {
        total_leaf.div_ceil(cols)
    };
    let bank_len = bank_width(p.profile, 0, two);

    let eta_leaf: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"folded/leaf-eta"));
    let r_u_leaf: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"folded/leaf-u"));
    let u_leaf_vec: [E4; PM60_D] = eq_e4(&r_u_leaf).try_into().unwrap();
    let mixes: [[E4; 2]; TIES] =
        core::array::from_fn(|_| core::array::from_fn(|_| tr.draw_e4(b"folded/leaf-mix")));

    let eq_c = eq_e4(&r_leaf[..6]);
    let eq_r = eq_e4(&r_leaf[6..]);

    let rhs_b = eval_root_dot(u_leaf, &eta_leaf, &u_leaf_vec);

    let adj_v: [[Ring60; PCS_RANK]; TIES] = core::array::from_fn(|tie| {
        let m1 = mixes[tie][1];
        core::array::from_fn(|k| {
            let ek = eta_leaf[k];
            let mut v = [0u64; PM60_D];
            for i in 0..PM60_D {
                v[i] = m1.dot(ek.mul(u_leaf_vec[i]));
            }
            let mut r = [0u64; PM60_D];
            r[0] = v[0];
            for j in 1..PM60_D {
                r[PM60_D - j] = sub60(0, v[j]);
            }
            transform_ring60(&mut r, false);
            r
        })
    });

    let eq_c_adj: [[Ring60; 4]; TIES] = core::array::from_fn(|tie| {
        let m0 = mixes[tie][0];
        core::array::from_fn(|comp| {
            let mut basis = [0u64; 4];
            basis[comp] = 1;
            let eb = E4(basis);
            let mut r = [0u64; PM60_D];
            r[0] = m0.dot(eb.mul(eq_c[0]));
            for j in 1..PM60_D {
                r[PM60_D - j] = sub60(0, m0.dot(eb.mul(eq_c[j])));
            }
            transform_ring60(&mut r, false);
            r
        })
    });

    let mut rows = Rows::default();
    let mut targets = Targets::default();
    for tie in 0..TIES {
        let m = &mixes[tie];
        targets[tie] = add60(m[0].dot(val_leaf), m[1].dot(rhs_b));
        let mut data_rings = vec![[0u64; PM60_D]; col_rings * cols];
        for rho in 0..s_leaf {
            let er = eq_r[rho];
            let mut acc = [0u64; PM60_D];
            for comp in 0..4 {
                let s = er.0[comp];
                if s != 0 {
                    let base = &eq_c_adj[tie][comp];
                    for i in 0..PM60_D {
                        acc[i] = add60(acc[i], mul60(base[i], s));
                    }
                }
            }
            data_rings[rho] = acc;
        }
        // The low remainder of row k has weight one: A X - L = root.
        for k in 0..PCS_RANK {
            data_rings[s_leaf + k] = adj_v[tie][k].map(|v| sub60(0, v));
        }
        let mut row = Vec::with_capacity((col_rings + bank_len) * cols);
        for col in 0..cols {
            let off = col * col_rings;
            row.extend_from_slice(&data_rings[off..off + col_rings]);
            let bank_start = row.len();
            row.resize(bank_start + bank_len, [0u64; PM60_D]);
            for (j, d) in DIGITS.into_iter().enumerate() {
                let slot = &mut row[bank_start + (col * MASK_RINGS + tie * LIMBS + j)];
                slot[0] = d;
                transform_ring60(slot, false);
            }
        }
        rows[tie] = row;
    }
    Some((rows, targets, adj_v, col_rings))
}

/// Full materialized terminal rows (`eq(r_leaf) + A_inner + bank`) for the prover.
pub fn build_leaf_terminal_rows(
    pcs_key: &PcsKey,
    p: &SpliffProof,
    tr: &mut Transcript,
    s_leaf: usize,
    u_leaf: &[Ring60; PCS_RANK],
    r_leaf: &[E4],
    val_leaf: E4,
) -> Option<(Rows, Targets)> {
    let (mut rows, targets, adj_v, col_rings) =
        build_leaf_terminal_factored(p, tr, s_leaf, u_leaf, r_leaf, val_leaf)?;
    let two = matches!(p.columns, 4 | 6);
    let bank_len = bank_width(p.profile, 0, two);
    let stride = col_rings + bank_len;
    for tie in 0..TIES {
        for rho in 0..s_leaf {
            let a_col: [Ring60; PCS_RANK] =
                core::array::from_fn(|k| pcs_key.inner[k * crate::pcs::PCS_BLOCK + rho]);
            let b_part = inner60(&a_col, &adj_v[tie]);
            let col = rho / col_rings;
            let dst = &mut rows[tie][col * stride + (rho % col_rings)];
            for i in 0..PM60_D {
                dst[i] = add60(dst[i], b_part[i]);
            }
        }
    }
    Some((rows, targets))
}

/// Complete standalone zero-replay verification of a universal folded `SPLF60` proof (`columns = 3`).
pub fn verify(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
) -> Option<()> {
    verify_inner::<true>(vk, statement, p, None)
}

/// Single-table unlinked specialization (`WITH_LINKS = false`) so single-table Wasm builds
/// dead-code-eliminate all multi-table `Hotwire`/`Shout`/`Twist` sumchecks (`-50 KiB` Wasm!).
pub(crate) fn verify_single_table(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
) -> Option<()> {
    verify_inner::<false>(vk, statement, p, None)
}

/// Bound the entire receipt before deriving any panel or PCS dimensions.
pub(crate) const MAX_ACTIVE_ROWS: usize = 1 << 30;

pub(crate) fn single_table_layout(s: &SrelBundle, active_rows: Vec<usize>, stmt: &[u8]) -> Option<Layout> {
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
    if m.checked_next_power_of_two().is_none()
        || public.div_ceil(8) > stmt.len()
    {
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
    if wide { b"folded/v3/k1024" } else { b"folded/v3" }
}

pub(crate) fn verify_inner<const WITH_LINKS: bool>(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
    summary: Option<&mut terminal::OpeningSummary>,
) -> Option<()> {
    if p.columns != 3 {
        return None;
    }
    let s = &vk.srel;
    if p.tables.len() != s.tables.len() || p.tables.is_empty() {
        return None;
    }
    let active_rows: Vec<usize> = p
        .tables
        .iter()
        .enumerate()
        .map(|(i, t)| (t.table_idx as usize == i).then(|| usize::try_from(t.active_rows).ok())?)
        .collect::<Option<_>>()?;
    // The largest table has distinct panel counts for K=128 and
    // K=1024. Validate *every* count below, including ragged tables.
    let wide = WITH_LINKS
        && p.tables.iter().any(|t| {
            t.active_rows > 512 && u64::from(t.num_panels) == t.active_rows.div_ceil(1024)
        });
    let l = if WITH_LINKS {
        Layout::for_folded(s, active_rows, statement, wide)?
    } else {
        single_table_layout(s, active_rows, statement)?
    };
    verify_schedule::<WITH_LINKS>(vk, statement, p, summary, l, wide, None)
}

pub(crate) fn verify_schedule<const WITH_LINKS: bool>(
    vk: &crate::VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
    summary: Option<&mut terminal::OpeningSummary>,
    l: Layout,
    wide: bool,
    b4: Option<Shape>,
) -> Option<()> {
    let s = &vk.srel;
    let z_bits = if b4.is_some() { 5 } else { 6 };

    let expected_tag = if b4.is_some() { 5 } else { 3 };
    if p.columns != expected_tag || p.cascade_commitments.len() < 3 * PCS_RANK {
        return None;
    }
    let mut roots = p.cascade_commitments.as_slice();
    let mut cursor = E4Cursor::new(&p.sumcheck_rounds);

    // The column family and panel width determine one transcript.
    let (uc_slice, rest) = roots.split_at_checked(PCS_RANK)?;
    roots = rest;
    let u_c: [Ring60; PCS_RANK] = uc_slice.try_into().ok()?;
    let domain = if b4.is_some() { b4_folded::DOMAIN } else { folded_domain(wide) };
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
    let joint_z = b4.is_none();
    let fl = FoldedLayout::for_schedule(s, &l, b4.as_ref())?;
    let expected_rings = fl.terminal_rings();
    for (i, table) in p.tables.iter().enumerate() {
        if table.pack_rows != 1
            || table.num_panels as usize != fl.p_cnt[i]
        {
            return None;
        }
    }

    // 2. Draw 3-way Tensor `Bin1` `J` and run link sumchecks (if non-linear).
    let j_mat = TensorBin1::new(&mut tr, fl.log_j)?;
    let link_op = if WITH_LINKS && fl.non_linear {
        Some(protocol::links(s, &l, &mut tr, &mut cursor)?)
    } else if fl.non_linear {
        return None;
    } else {
        None
    };

    // 3. Read `U_YGZ` (before `Alpha`!).
    let (uy_slice, rest) = roots.split_at_checked(PCS_RANK)?;
    roots = rest;
    let u_ygz: [Ring60; PCS_RANK] = uy_slice.try_into().ok()?;
    tr.absorb_rings(b"folded/u-ygz", &u_ygz);

    // 4. Only schedules with a separate Z commitment send its root here.
    let alpha = crate::links::fold::alpha(&mut tr, fl.k);
    let mut u_z = [[0; PM60_D]; PCS_RANK];
    if !joint_z {
        let (uz_slice, rest) = roots.split_at_checked(PCS_RANK)?;
        roots = rest;
        u_z.copy_from_slice(uz_slice);
        tr.absorb_rings(b"folded/u-z", &u_z);
    }

    // 5. Read `u_0` (commitment to combined `W_0`) BEFORE drawing Stage-2 challenges!
    // A tree root, or the column images of a W0 short enough to be a leaf.
    let (u_0, rest) = roots.split_at_checked(layers::commitment_rings(fl.w0_total))?;
    roots = rest;
    tr.absorb_rings(b"folded/u-0", u_0);
    let lookup = match &b4 {
        Some(shape) => Some(b4_folded::Lookup::verify(shape, &mut tr, &mut cursor)?),
        None => None,
    };

    // 6. Stage-2 `(V6)+(V7)` Gram sumcheck in `E4`!
    let lambda: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-lam"));
    let mu: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-mu"));
    let gamma_diag = tr.draw_e4(b"folded/gram-diag");
    let v_gram_start = cursor.next_e4()?;
    tr.absorb_e4(&v_gram_start);

    let gram_vars = fl.v_bits + fl.p_bits + fl.t_bits;
    let (r_gram, g_claim) =
        run_e4_sumcheck(&mut tr, &mut cursor, b"folded/gram-sc", gram_vars, v_gram_start)?;
    let val_f = cursor.next_e4()?;
    let val_g = cursor.next_e4()?;
    tr.absorb_e4(&val_f);
    tr.absorb_e4(&val_g);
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
    if val_f.mul(val_g.sub(gamma_diag.mul(ind_valid))) != g_claim {
        return None;
    }

    // 7. Draw Stage-2 linear-check challenges for `(V8)`, `(V4)`, `(V5)`, `links`, and tree checks on `W_0`.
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

    let weights = b4
        .as_ref()
        .map(|shape| b4_folded::Weights::draw(&mut tr, shape.rings()));
    let gamma_0 = tr.draw_e4(b"folded/w0-batch");

    let mut lin_wire_w = Vec::with_capacity(s.tables.len());
    let mut lin_rhs = Vec::with_capacity(s.tables.len());
    let mut pub_off = 0usize;
    let plans = s
        .columns
        .get_or_init(|| s.tables.iter().map(columns::Columns::prepare).collect());
    for (t, spec) in s.tables.iter().enumerate() {
        let (ww, trhs) = linear_ports(
            spec,
            &l,
            t,
            pub_off,
            statement,
            &alpha,
            &r_lin_p[t],
            gamma_lin,
            &beta_lin,
            plans[t].as_ref(),
        );
        lin_wire_w.push(ww);
        lin_rhs.push(trhs);
        pub_off += l.n[t] * spec.public_ties as usize;
    }

    let mut target_0 = E4::ZERO;
    let mut g_pow = E4::ONE;

    target_0 = target_0.add(g_pow.mul(val_f));
    g_pow = g_pow.mul(gamma_0);
    target_0 = target_0.add(g_pow.mul(val_g));
    g_pow = g_pow.mul(gamma_0);

    let alpha_lam = alpha_mix(&alpha, &lambda);
    let alpha_mu = alpha_mix(&alpha, &mu);
    let mut g_weights = Vec::with_capacity(fl.k * (fl.k + 1) / 2);
    let mut g_w_sum = E4::ZERO;
    for a in 0..fl.k {
        for b in 0..=a {
            let w_ab = if a == b {
                alpha_lam[a].mul(alpha_mu[a]).sub(gamma_diag.mul(alpha_lam[a]))
            } else {
                alpha_lam[a]
                    .mul(alpha_mu[b])
                    .add(alpha_lam[b].mul(alpha_mu[a]))
            };
            g_weights.push(w_ab);
            g_w_sum = g_w_sum.add(w_ab);
        }
    }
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
    if let Some(check) = &lookup {
        target_0 = target_0.add(g_pow.mul(check.target));
        g_pow = g_pow.mul(gamma_0).mul(gamma_0);
    } else {
        let off_c_base = e4_sum(&alpha_bc)
            .mul(e4_sum(&eta_c))
            .mul(e4_sum(&u_c_vec))
            .scale(DIGIT_OFFSET);
        for t in 0..s.tables.len() {
            let sp = e4_sum(&eq_e4(&r_c_p[t])[..fl.c_panels(t)]);
            let ssb = e4_sum(&eq_e4(&r_c_sb[t])[..fl.sb_cnt[t]]);
            target_0 = target_0.add(g_pow.mul(sp.mul(ssb).mul(off_c_base)));
            g_pow = g_pow.mul(gamma_0);
        }
    }
    g_pow = g_pow.mul(gamma_0).mul(gamma_0);

    if WITH_LINKS {
        if let Some(op) = &link_op {
            let rhs_link = link_target(&alpha, &beta_link, &op.z);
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

    // 8. Run degree-2 `E4` sumcheck `<L_0, W_0> == target_0` over `log_2(64 * w0_total)` vars!
    let w0_vars = 6 + fl.w0_total.next_power_of_two().ilog2() as usize;
    let (r_0, w0_claim) = run_e4_sumcheck(&mut tr, &mut cursor, b"folded/w0-sc", w0_vars, target_0)?;
    let val_0 = cursor.next_e4()?;
    tr.absorb_e4(&val_0);

    // 9. Evaluate `L_0(r_0)` in `O(sum_t |TableSpec_t| + 256*(n1+n2+n3) + 14*256 + 12*1024)`!
    let r0_c: [E4; 6] = r_0[..6].try_into().ok()?;
    let r0_r = &r_0[6..];
    let eq0_c: [E4; PM60_D] = eq_e4(&r0_c).try_into().unwrap();
    let eq_gv = eq_e4(r_gv);
    let eq_gp = eq_e4(r_gp);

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
                let eq_wr = eq_e4(&rt[..lw]);
                let eq_pr = eq_e4(&rt[lw..lw + lp]);
                let r_pl = &rt[lw + lp..lw + lp + z_bits];
                let p_dot = e4_dot(&eq_gp[..fl.p_cnt[t]], &eq_pr[..fl.p_cnt[t]]);
                let vw = transpose_v_spec(spec, fl.has_partial[t], &eq_gv[..fl.v_cnt[t]]);
                let w_dot = ring_dot(&vw, &eq_wr, &eq0_c);
                let base = pt.mul(wt).mul(p_dot).mul(w_dot);
                ef_eval = ef_eval.add(base.mul(eval_z_planes(r_pl, &lambda)));
                eg_eval = eg_eval.add(base.mul(eval_z_planes(r_pl, &mu)));
            }
        }
        l0_eval = l0_eval.add(g_pow.mul(ef_eval));
        g_pow = g_pow.mul(gamma_0);
        l0_eval = l0_eval.add(g_pow.mul(eg_eval));
        g_pow = g_pow.mul(gamma_0);
    }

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
                let g_dot = ring_dot(&g_weights, &eq_gr, &eq0_c);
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
                let eq_pr = eq_e4(&rt[lw..lw + lp]);
                let r_pl = &rt[lw + lp..lw + lp + z_bits];
                let eq_lp = eq_e4(&r_lin_p[t]);
                let p_dot = e4_dot(&eq_lp[..fl.p_cnt[t]], &eq_pr[..fl.p_cnt[t]]);
                let w_dot = ring_dot(&lin_wire_w[t], &eq_wr, &eq0_c);
                l0_eval = l0_eval.add(
                    g_pow
                        .mul(pt)
                        .mul(p_dot)
                        .mul(w_dot)
                        .mul(eval_z_planes(r_pl, &beta_lin)),
                );
            }
        }
        g_pow = g_pow.mul(gamma_0);
    }

    if let (Some(shape), Some(weights), Some(check)) = (&b4, &weights, &lookup) {
        l0_eval = l0_eval.add(g_pow.mul(check.eval(shape, &fl, &r_0)));
        g_pow = g_pow.mul(gamma_0);
        let bridge = weights.eval(
            vk,
            shape,
            &fl,
            &eq_e4(&r_c_p[0]),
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
    } else {
        // Eq (V4): `A_inner Z - C Alpha` per table (LHS merges directly into `w0_a_weights` — ZERO extra `A` scan!)
        for t in 0..s.tables.len() {
            let eq_cp = eq_e4(&r_c_p[t]);
            let eq_csb = eq_e4(&r_c_sb[t]);
            if p_z0 != E4::ZERO {
                let zseg = fl.z_segs[t];
                let pt = p_z0.mul(zseg.prefix_weight(r_z0));
                if pt != E4::ZERO {
                    let lw = fl.w_pad_rings[t].ilog2() as usize;
                    let lp = fl.p_pad[t].ilog2() as usize;
                    let rt = &r_z0[..zseg.log_align];
                    let eq_wr = eq_e4(&rt[..lw]);
                    let eq_pr = eq_e4(&rt[lw..lw + lp]);
                    let r_pl = &rt[lw + lp..lw + lp + z_bits];
                    let pack = fl.c_pack[t];
                    let scale = g_pow.mul(pt).mul(eval_z_planes(r_pl, &beta_c));
                    for lane in 0..pack {
                        let panel_dot = (lane..fl.p_cnt[t])
                            .step_by(pack)
                            .fold(E4::ZERO, |acc, p| acc.add(eq_cp[p / pack].mul(eq_pr[p])));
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
                    let sb_dot = e4_dot(
                        &eq_csb[..fl.sb_cnt[t]],
                        &eq_e4(&rt[lk..lk + lsb])[..fl.sb_cnt[t]],
                    );
                    let p_dot = e4_dot(
                        &eq_cp[..fl.c_panels(t)],
                        &eq_e4(&rt[lk + lsb..lk + lsb + lp])[..fl.c_panels(t)],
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
                ev = ev.add(pt.mul(j_ev).mul(eval_z_planes(r_pl, &beta_j)));
            }
        }
        if p_y0 != E4::ZERO {
            let py = p_y0.mul(fl.y_seg.prefix_weight(r_y0));
            if py != E4::ZERO {
                let log_y_rings = (BIN1_R / PM60_D).ilog2() as usize;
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
                let w_pad = fl.w_pad_rings[t] * PM60_D;
                let lw = fl.w_pad_rings[t].ilog2() as usize;
                let lp = fl.p_pad[t].ilog2() as usize;
                let rt = &r_z0[..zseg.log_align];
                let eq_wr = eq_e4(&rt[..lw]);
                let eq_pr = eq_e4(&rt[lw..lw + lp]);
                let eq_lp = eq_e4(&r_lin_p[t]);
                let r_pl = &rt[lw + lp..lw + lp + z_bits];

                // Term A: live panels `p < p_cnt[t]`, padded wires `nw <= w < w_pad`
                let mut p_live = E4::ZERO;
                for p in 0..fl.p_cnt[t] {
                    p_live = p_live.add(eq_lp[p].mul(eq_pr[p]));
                }
                let mut w_pad_dot = E4::ZERO;
                let mut gwp = E4::ONE;
                let first_full_ring = nw.div_ceil(PM60_D);
                let tail_end = (first_full_ring * PM60_D).min(w_pad);
                if nw < tail_end {
                    let er = eq_wr[nw / PM60_D];
                    let mut inner = E4::ZERO;
                    for w in nw..tail_end {
                        inner = inner.add(gwp.mul(eq0_c[w % PM60_D]));
                        gwp = gwp.mul(gamma_pad);
                    }
                    w_pad_dot = w_pad_dot.add(inner.mul(er));
                }
                if first_full_ring < fl.w_pad_rings[t] {
                    let c_pow = pow_eq_e4(gamma_pad, &r0_c);
                    let mut g64 = gamma_pad;
                    for _ in 0..6 {
                        g64 = g64.mul(g64);
                    }
                    let mut r_acc = E4::ZERO;
                    for rr in first_full_ring..fl.w_pad_rings[t] {
                        r_acc = r_acc.add(gwp.mul(eq_wr[rr]));
                        gwp = gwp.mul(g64);
                    }
                    w_pad_dot = w_pad_dot.add(r_acc.mul(c_pow));
                }
                // Term B: padded panels `p_cnt[t] <= p < p_pad[t]`, all wires `0..w_pad`
                let mut p_dead = E4::ZERO;
                for p in fl.p_cnt[t]..fl.p_pad[t] {
                    p_dead = p_dead.add(eq_lp[p].mul(eq_pr[p]));
                }
                let w_all_dot = if p_dead != E4::ZERO {
                    let mut rw = Vec::with_capacity(6 + lw);
                    rw.extend_from_slice(&r0_c);
                    rw.extend_from_slice(&rt[..lw]);
                    pow_eq_e4(gamma_pad, &rw)
                } else {
                    E4::ZERO
                };
                let term = p_live.mul(w_pad_dot).add(p_dead.mul(w_all_dot));
                ev = ev.add(pt.mul(term).mul(eval_z_planes(r_pl, &beta_lin)));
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
                    let panels = b4_folded::eq_dot(
                        &op.r[low..low + lp],
                        &rt[lw..lw + lp],
                        fl.p_cnt[t],
                    );
                    let wires = ring_dot(ws, &eq_wr, &eq0_c);
                    let weight = pt.mul(panels).mul(wires);
                    ev = ev.add(weight.mul(eval_z_planes(r_pl, &beta_link)));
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
    let w0_ker = negacyclic_kernel(&eq0_c, &u_c_vec);
    let pcs_key = vk.pcs_key();
    l0_eval = l0_eval.add(pcs_key.eval_prefix_batched(&w0_batch, r0_r, &w0_ker));

    if l0_eval.mul(val_0) != w0_claim {
        return None;
    }

    // 10. Verify recursive PCS layers from `W_0` down to `W_leaf` (`<= PCS_LEAF_MAX` rings)!
    let leaf = layers::verify(
        pcs_key,
        &mut tr,
        &mut roots,
        &mut cursor,
        fl.w0_total,
        fl.fold_extra(),
        u_0,
        r_0,
        val_0,
    )?;
    let (s_leaf, u_leaf, r_leaf, val_leaf) = (leaf.width, leaf.root, leaf.point, leaf.value);
    if s_leaf != expected_rings || !roots.is_empty() {
        return None;
    }
    cursor.finish()?;

    // 11. Bind Stage-1/PCS transcript anchor into the terminal opening and verify Whiteout/SHUTTLE/StatLhlZk!
    let folded_anchor = tr.squeeze_digest(b"folded/terminal-bind");
    let mut term_tr = terminal::begin(p);
    term_tr.absorb_bytes(b"folded-anchor", &folded_anchor);
    let (linear, rhs, adj_v, _) =
        build_leaf_terminal_factored(p, &mut term_tr, s_leaf, &u_leaf, &r_leaf, val_leaf)?;
    terminal::check_constants(&p.linear_tie_rings, rhs)?;
    let root: Vec<_> = p.root_commitment.iter().map(spliff_core::codec::expand_root).collect();
    let extra = terminal::LeafAExtra { pcs_key, adj_v, s_leaf };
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
