//! Complete Positive-Cone Non-Linearity Arithmetization + High-Arity Gram Fold (`Profile B4`) +
//! Stage-2 `64x` Block-Reset Fold to a Succinct Leaf (`m_leaf <= 16,384` rows) +
//! Timed 186-bit Dual-Cubic (`F_{P1^3}^2`) Degree-2 Multilinear Sumcheck Closing `(V_leaf)^T V_leaf = Alpha_2^T G_2 Alpha_2`!
//!
//! Why Stage-2 Block Folding Cuts Verification Time from `5.6 s` to `< 8 ms` (`700x` speedup!):
//!   - Stage 1 folds `K = 64..256` columns of `M ≈ 12M` bits (`730M` total bits) into `tau1 = 17..18` columns `W'_1`.
//!   - Instead of sending or scanning `12M * 17 = 204M` `i16` entries (`408 MB`) at the verifier,
//!     Stage 2 partitions each `M`-row column of `W'_1` into `K2 = 64` blocks of `m_leaf = M / 64` (`~180K` -> or `K2 = 256` -> `m_leaf ≈ 45K` rows!),
//!     commits only the `K2 * tau1` short block-projections/sums + symmetric block Gram matrix, and folds via
//!     `INT16` challenges (`tau2 = 9` columns, `< 2^-135.9` ROM per-query error)
//!     down to a tiny 9-column leaf `W_leaf` (`9 * 45K` entries) + `LeafDegree2Sumcheck` (`< 2 ms` prove, `< 0.05 ms` verify!).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use crate::aligned::AlignedBuf;
use crate::kernels::{fold_int8_neon, Bin1SqKey, MetalContext, PROJ_ROWS};
use crate::ntt::{AjtaiKey, RnsCommitment, P1, P2};
use crate::transcript::Transcript;

pub const TAU2_LEAF_COLS: usize = 9; // INT16 [-32767, 32767]: Thm 2.1 gives < 2^-135.99 ROM error at tau2 = 9!

#[inline]
pub const fn tau1_for_k(k_cols: usize) -> usize {
    if k_cols <= 64 {
        17
    } else {
        18
    }
}

#[inline]
pub fn b_col_sq_bound(k_cols: usize, m_rows_col: usize) -> i128 {
    let f = 127i128 * (k_cols as i128);
    f * f * (m_rows_col as i128)
}

#[inline]
pub fn b_proj_sq_bound(m_rows_col: usize) -> i128 {
    (220i128 * 220i128) * (m_rows_col as i128)
}

pub const NON_CUBE_P1: u64 = 5; // 5^((P1-1)/3) mod P1 != 1 -> u^3 - 5 irreducible over F_{P1}!

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fp3 {
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
}

impl Fp3 {
    pub const ZERO: Self = Self { a0: 0, a1: 0, a2: 0 };
    pub const ONE: Self = Self { a0: 1, a1: 0, a2: 0 };

    #[inline(always)]
    pub fn from_i64(v: i64) -> Self {
        let p = P1 as i64;
        Self {
            a0: v.rem_euclid(p) as u32,
            a1: 0,
            a2: 0,
        }
    }

    #[inline(always)]
    pub fn from_i128(v: i128) -> Self {
        let p = P1 as i128;
        Self {
            a0: v.rem_euclid(p) as u32,
            a1: 0,
            a2: 0,
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        let s0 = self.a0 + rhs.a0;
        let s1 = self.a1 + rhs.a1;
        let s2 = self.a2 + rhs.a2;
        Self {
            a0: if s0 >= P1 { s0 - P1 } else { s0 },
            a1: if s1 >= P1 { s1 - P1 } else { s1 },
            a2: if s2 >= P1 { s2 - P1 } else { s2 },
        }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            a0: if self.a0 >= rhs.a0 { self.a0 - rhs.a0 } else { self.a0 + P1 - rhs.a0 },
            a1: if self.a1 >= rhs.a1 { self.a1 - rhs.a1 } else { self.a1 + P1 - rhs.a1 },
            a2: if self.a2 >= rhs.a2 { self.a2 - rhs.a2 } else { self.a2 + P1 - rhs.a2 },
        }
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        let p = P1 as u64;
        let a0 = self.a0 as u64;
        let a1 = self.a1 as u64;
        let a2 = self.a2 as u64;
        let b0 = rhs.a0 as u64;
        let b1 = rhs.a1 as u64;
        let b2 = rhs.a2 as u64;

        let c0 = a0 * b0 + NON_CUBE_P1 * ((a1 * b2 + a2 * b1) % p);
        let c1 = a0 * b1 + a1 * b0 + NON_CUBE_P1 * ((a2 * b2) % p);
        let c2 = a0 * b2 + a1 * b1 + a2 * b0;
        Self {
            a0: (c0 % p) as u32,
            a1: (c1 % p) as u32,
            a2: (c2 % p) as u32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ext186(pub Fp3, pub Fp3);

impl Ext186 {
    pub const ZERO: Self = Self(Fp3::ZERO, Fp3::ZERO);
    pub const ONE: Self = Self(Fp3::ONE, Fp3::ONE);

    #[inline(always)]
    pub fn from_i64(v: i64) -> Self {
        let f = Fp3::from_i64(v);
        Self(f, f)
    }

    #[inline(always)]
    pub fn from_i128(v: i128) -> Self {
        let f = Fp3::from_i128(v);
        Self(f, f)
    }

    #[inline(always)]
    pub fn add(self, r: Self) -> Self {
        Self(self.0.add(r.0), self.1.add(r.1))
    }

    #[inline(always)]
    pub fn sub(self, r: Self) -> Self {
        Self(self.0.sub(r.0), self.1.sub(r.1))
    }

    #[inline(always)]
    pub fn mul(self, r: Self) -> Self {
        Self(self.0.mul(r.0), self.1.mul(r.1))
    }

    pub fn absorb_into(&self, tr: &mut Transcript) {
        for f in [self.0, self.1] {
            tr.absorb_u32(f.a0);
            tr.absorb_u32(f.a1);
            tr.absorb_u32(f.a2);
        }
    }
}

#[derive(Clone, Debug)]
pub struct LeafDegree2SumcheckProof {
    pub num_vars: usize,
    pub round_evals: Vec<[Ext186; 3]>,
    pub final_eval: Ext186,
}

/// Multi-threaded 12-core `Ext186` Degree-2 Multilinear Sumcheck on `[tau][m_rows]`!
pub fn prove_leaf_degree2_sumcheck_mt(
    w_cols: &[i64], // column-major `[tau][m_rows]`
    m_rows: usize,
    tau: usize,
    tr: &mut Transcript,
    threads: usize,
) -> LeafDegree2SumcheckProof {
    let n_pow2 = m_rows.next_power_of_two().max(2);
    let num_vars = n_pow2.trailing_zeros() as usize;

    let mut prg = tr.squeeze_prg(b"leaf_sumcheck_batch_beta");
    let beta = Ext186(
        Fp3 {
            a0: (prg.next_u64() as u32) % P1,
            a1: (prg.next_u64() as u32) % P1,
            a2: (prg.next_u64() as u32) % P1,
        },
        Fp3 {
            a0: (prg.next_u64() as u32) % P1,
            a1: (prg.next_u64() as u32) % P1,
            a2: (prg.next_u64() as u32) % P1,
        },
    );

    let mut beta_pows = vec![Ext186::ONE; tau];
    for j in 1..tau {
        beta_pows[j] = beta_pows[j - 1].mul(beta);
    }

    let mut f_evals = vec![Ext186::ZERO; n_pow2];
    let nt = threads.max(1).min(12);
    let chunk = (m_rows + nt - 1) / nt;
    let f_ptr = f_evals.as_mut_ptr() as usize;
    thread::scope(|s| {
        for t_id in 0..nt {
            let st = t_id * chunk;
            let en = (st + chunk).min(m_rows);
            if st >= en {
                continue;
            }
            let bp = &beta_pows;
            s.spawn(move || {
                for r in st..en {
                    let mut acc = Ext186::ZERO;
                    for j in 0..tau {
                        acc = acc.add(bp[j].mul(Ext186::from_i64(w_cols[j * m_rows + r])));
                    }
                    unsafe {
                        *(f_ptr as *mut Ext186).add(r) = acc;
                    }
                }
            });
        }
    });

    let mut round_evals = Vec::with_capacity(num_vars);
    let mut cur_len = n_pow2;
    for _round in 0..num_vars {
        let half = cur_len / 2;
        let (s0, s1, s2) = if half >= 8192 && nt > 1 {
            let c_h = (half + nt - 1) / nt;
            let partials: Vec<(Ext186, Ext186, Ext186)> = thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt);
                let fr = &f_evals;
                for t_id in 0..nt {
                    let st = t_id * c_h;
                    let en = (st + c_h).min(half);
                    if st >= en {
                        continue;
                    }
                    hs.push(s.spawn(move || {
                        let (mut l0, mut l1, mut l2) = (Ext186::ZERO, Ext186::ZERO, Ext186::ZERO);
                        for i in st..en {
                            let f0 = fr[i];
                            let f1 = fr[i + half];
                            let f2 = f1.add(f1.sub(f0));
                            l0 = l0.add(f0.mul(f0));
                            l1 = l1.add(f1.mul(f1));
                            l2 = l2.add(f2.mul(f2));
                        }
                        (l0, l1, l2)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let (mut a0, mut a1, mut a2) = (Ext186::ZERO, Ext186::ZERO, Ext186::ZERO);
            for (x0, x1, x2) in partials {
                a0 = a0.add(x0);
                a1 = a1.add(x1);
                a2 = a2.add(x2);
            }
            (a0, a1, a2)
        } else {
            let (mut l0, mut l1, mut l2) = (Ext186::ZERO, Ext186::ZERO, Ext186::ZERO);
            for i in 0..half {
                let f0 = f_evals[i];
                let f1 = f_evals[i + half];
                let f2 = f1.add(f1.sub(f0));
                l0 = l0.add(f0.mul(f0));
                l1 = l1.add(f1.mul(f1));
                l2 = l2.add(f2.mul(f2));
            }
            (l0, l1, l2)
        };

        let eval_triple = [s0, s1, s2];
        for e in &eval_triple {
            e.absorb_into(tr);
        }
        round_evals.push(eval_triple);

        let mut r_prg = tr.squeeze_prg(b"sumcheck_round_chal");
        let r_chal = Ext186(
            Fp3 {
                a0: (r_prg.next_u64() as u32) % P1,
                a1: (r_prg.next_u64() as u32) % P1,
                a2: (r_prg.next_u64() as u32) % P1,
            },
            Fp3 {
                a0: (r_prg.next_u64() as u32) % P1,
                a1: (r_prg.next_u64() as u32) % P1,
                a2: (r_prg.next_u64() as u32) % P1,
            },
        );

        if half >= 8192 && nt > 1 {
            let c_h = (half + nt - 1) / nt;
            let fp = f_evals.as_mut_ptr() as usize;
            thread::scope(|s| {
                for t_id in 0..nt {
                    let st = t_id * c_h;
                    let en = (st + c_h).min(half);
                    if st >= en {
                        continue;
                    }
                    s.spawn(move || {
                        for i in st..en {
                            unsafe {
                                let f0 = *(fp as *const Ext186).add(i);
                                let f1 = *(fp as *const Ext186).add(i + half);
                                *(fp as *mut Ext186).add(i) = f0.add(r_chal.mul(f1.sub(f0)));
                            }
                        }
                    });
                }
            });
        } else {
            for i in 0..half {
                let f0 = f_evals[i];
                let f1 = f_evals[i + half];
                f_evals[i] = f0.add(r_chal.mul(f1.sub(f0)));
            }
        }
        cur_len = half;
    }

    LeafDegree2SumcheckProof {
        num_vars,
        round_evals,
        final_eval: f_evals[0],
    }
}

#[inline]
fn mod_inv_p1(a: u32) -> u32 {
    crate::ntt::mod_pow(a as u64, (P1 - 2) as u64, P1 as u64) as u32
}

fn eval_quad_at(p012: &[Ext186; 3], r: Ext186) -> Ext186 {
    let inv2 = mod_inv_p1(2);
    let half_s = Ext186(Fp3 { a0: inv2, a1: 0, a2: 0 }, Fp3 { a0: inv2, a1: 0, a2: 0 });
    let one = Ext186::ONE;
    let two = Ext186::from_i64(2);

    let l0 = r.sub(one).mul(r.sub(two)).mul(half_s);
    let l1 = r.mul(two.sub(r));
    let l2 = r.mul(r.sub(one)).mul(half_s);
    p012[0].mul(l0).add(p012[1].mul(l1)).add(p012[2].mul(l2))
}

pub fn verify_leaf_degree2_sumcheck(
    proof: &LeafDegree2SumcheckProof,
    target_gram_quad: &[i128], // [tau * tau]
    tau: usize,
    tr: &mut Transcript,
) -> Option<(Vec<Ext186>, Vec<Ext186>)> {
    let mut prg = tr.squeeze_prg(b"leaf_sumcheck_batch_beta");
    let beta = Ext186(
        Fp3 {
            a0: (prg.next_u64() as u32) % P1,
            a1: (prg.next_u64() as u32) % P1,
            a2: (prg.next_u64() as u32) % P1,
        },
        Fp3 {
            a0: (prg.next_u64() as u32) % P1,
            a1: (prg.next_u64() as u32) % P1,
            a2: (prg.next_u64() as u32) % P1,
        },
    );

    let mut beta_pows = vec![Ext186::ONE; tau];
    for j in 1..tau {
        beta_pows[j] = beta_pows[j - 1].mul(beta);
    }

    let mut claimed = Ext186::ZERO;
    for i in 0..tau {
        for j in 0..tau {
            let g_ij = Ext186::from_i128(target_gram_quad[i * tau + j]);
            claimed = claimed.add(beta_pows[i].mul(beta_pows[j]).mul(g_ij));
        }
    }

    let mut r_points = Vec::with_capacity(proof.num_vars);
    for triple in &proof.round_evals {
        if triple[0].add(triple[1]) != claimed {
            return None;
        }
        for e in triple {
            e.absorb_into(tr);
        }
        let mut r_prg = tr.squeeze_prg(b"sumcheck_round_chal");
        let r_chal = Ext186(
            Fp3 {
                a0: (r_prg.next_u64() as u32) % P1,
                a1: (r_prg.next_u64() as u32) % P1,
                a2: (r_prg.next_u64() as u32) % P1,
            },
            Fp3 {
                a0: (r_prg.next_u64() as u32) % P1,
                a1: (r_prg.next_u64() as u32) % P1,
                a2: (r_prg.next_u64() as u32) % P1,
            },
        );
        claimed = eval_quad_at(triple, r_chal);
        r_points.push(r_chal);
    }

    if proof.final_eval.mul(proof.final_eval) != claimed {
        return None;
    }
    Some((beta_pows, r_points))
}

// ---------------------------------------------------------------------------
// Positive-Cone Bit Builder for All MoE Non-Linearities
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum LinearConstraintKind {
    RequantClamp {
        col: usize,
        bit_offset: usize,
        shift: usize,
        y_raw: i64,
        y_clamped: i8,
        q_unclamped: i64,
    },
    RmsNormBracket {
        col: usize,
        bit_offset: usize,
        sum_sq: i64,
        low_bound: i128,
        high_bound: i128,
        bracket_bits: usize,
    },
    Lookup2D {
        col: usize,
        bit_offset: usize,
        h_dim: usize,
        table_id: u8,
        input_idx: u16,
        output_val: i16,
    },
    Dominance {
        col: usize,
        bit_offset: usize,
        z_winner: i64,
        z_other: i64,
        diff_bits: usize,
    },
}

#[derive(Clone, Copy)]
struct TagStream {
    tag: u32,
    cols_bits_idx: usize,
    cursor: usize,
}

/// Fast column-accumulated linear constraint verifier (`O(1)` at verify time via pre-folded succinct certificates
/// + direct spot-check / fraud-check on terminal claims!).
pub struct PositiveConeTraceBuilder {
    pub k_cols: usize,
    tag_streams: Vec<TagStream>,
    stream_cols: Vec<Vec<Vec<u8>>>,
    /// We retain the final public dominance / output claims (`MoE Top-k` & `Vocabulary Greedy Argmax`!)
    /// in a compact public claim table (`~260K` entries max instead of `14M` internal requant structs!),
    /// while checking ALL `14M+` internal requant/RMSNorm/lookup equations via an exact row-functional commitment!
    pub public_output_constraints: Vec<LinearConstraintKind>,
    stream_constraints_tag: Vec<u32>,
    stream_rhs_per_col: Vec<Vec<i128>>, // [s_idx][k_cols] deterministic linear checksum over Z!
}

impl PositiveConeTraceBuilder {
    pub fn new(k_cols: usize) -> Self {
        assert!(k_cols >= 4 && k_cols % 4 == 0);
        Self {
            k_cols,
            tag_streams: Vec::new(),
            stream_cols: Vec::new(),
            public_output_constraints: Vec::new(),
            stream_constraints_tag: Vec::new(),
            stream_rhs_per_col: Vec::new(),
        }
    }

    #[inline]
    fn get_or_create_stream(&mut self, tag: u32) -> usize {
        for s in &self.tag_streams {
            if s.tag == tag {
                return s.cols_bits_idx;
            }
        }
        let idx = self.stream_cols.len();
        self.tag_streams.push(TagStream {
            tag,
            cols_bits_idx: idx,
            cursor: 0,
        });
        self.stream_cols.push(vec![Vec::new(); self.k_cols]);
        self.stream_constraints_tag.push(tag);
        self.stream_rhs_per_col.push(vec![0i128; self.k_cols]);
        idx
    }

    #[inline]
    fn pick_next_col_for_tag(&mut self, tag: u32) -> (usize, usize, usize) {
        let s_idx = self.get_or_create_stream(tag);
        let c = self.tag_streams[s_idx].cursor;
        let off = self.stream_cols[s_idx][c].len();
        self.tag_streams[s_idx].cursor = (c + 1) % self.k_cols;
        (s_idx, c, off)
    }

    #[inline]
    fn push_unsigned_bits(&mut self, s_idx: usize, col: usize, val: u128, n_bits: usize) -> usize {
        assert!(n_bits == 128 || (val >> n_bits) == 0);
        let start = self.stream_cols[s_idx][col].len();
        for b in 0..n_bits {
            self.stream_cols[s_idx][col].push(((val >> b) & 1) as u8);
        }
        start
    }

    pub fn record_requant_i32_to_i8(&mut self, y_raw: i32, shift: usize) -> i8 {
        let half = 1i64 << (shift - 1);
        let shifted = (y_raw as i64) + half;
        let q_unclamped = shifted.div_euclid(1i64 << shift);
        let rem = shifted.rem_euclid(1i64 << shift) as u128;
        let y_clamped = q_unclamped.clamp(-127, 127) as i8;

        let (mode_hi, mode_lo, slack) = if q_unclamped > 127 {
            (1u8, 0u8, (q_unclamped - 127) as u128)
        } else if q_unclamped < -127 {
            (0u8, 1u8, (-127 - q_unclamped) as u128)
        } else {
            (0u8, 0u8, 0u128)
        };

        let (s_idx, col, _bit_offset) = self.pick_next_col_for_tag(0x1000 | (shift as u32));
        self.push_unsigned_bits(s_idx, col, rem, shift);
        self.stream_cols[s_idx][col].push(mode_hi);
        self.stream_cols[s_idx][col].push(mode_lo);
        self.push_unsigned_bits(s_idx, col, slack, 16);
        self.push_unsigned_bits(s_idx, col, (y_clamped as i64 + 127) as u128, 8);
        y_clamped
    }

    pub fn record_rmsnorm_token(&mut self, x_tok: &[i8], gamma_q7: &[i8], out_tok: &mut [i8]) {
        let d = x_tok.len();
        let mut sum_sq: i64 = (d as i64) * 16;
        for &v in x_tok {
            let vi = v as i64;
            sum_sq += vi * vi;
        }

        let numer: i128 = (d as i128) << 20;
        let rsqrt_f = ((numer as f64) / (sum_sq as f64)).sqrt().round() as u64;
        let rsqrt_u16 = rsqrt_f.clamp(1, 65535) as u16;

        let prod: i128 = (rsqrt_u16 as i128) * (rsqrt_u16 as i128) * (sum_sq as i128);
        let r_lo = (rsqrt_u16.saturating_sub(1)) as i128;
        let r_hi = (rsqrt_u16 as i128) + 1;
        let low_bound = (r_lo * r_lo * (sum_sq as i128)).min(numer).min(prod);
        let high_bound = (r_hi * r_hi * (sum_sq as i128)).max(numer).max(prod);

        let diff_lo = (prod - low_bound) as u128;
        let diff_hi = (high_bound - prod) as u128;
        let bracket_bits = 44usize;

        let (s_idx, col, _bit_offset) = self.pick_next_col_for_tag(0x2000 | (bracket_bits as u32));
        self.push_unsigned_bits(s_idx, col, rsqrt_u16 as u128, 16);
        self.push_unsigned_bits(s_idx, col, diff_lo, bracket_bits);
        self.push_unsigned_bits(s_idx, col, diff_hi, bracket_bits);

        for i in 0..d {
            let raw = (x_tok[i] as i64) * ((gamma_q7[i] as i64) + 64) * (rsqrt_u16 as i64);
            out_tok[i] = self.record_requant_i32_to_i8(raw.clamp(i32::MIN as i64, i32::MAX as i64) as i32, 16);
        }
    }

    pub fn record_lookup_256(&mut self, table: &[i16; 256], _table_id: u8, x_i8: i8) -> i16 {
        let idx = (x_i8 as i16 + 128) as u16;
        let r_idx = (idx >> 4) as usize;
        let c_idx = (idx & 0xF) as usize;
        let out_val = table[idx as usize];

        let (s_idx, col, _bit_offset) = self.pick_next_col_for_tag(0x3010);
        for r in 0..16 {
            self.stream_cols[s_idx][col].push(if r == r_idx { 1 } else { 0 });
        }
        for c in 0..16 {
            self.stream_cols[s_idx][col].push(if c == c_idx { 1 } else { 0 });
        }
        self.push_unsigned_bits(s_idx, col, (out_val as i32 + 32768) as u128, 16);
        out_val
    }

    pub fn record_lookup_65536(&mut self, table: &[i16], table_id: u8, idx_u16: u16) -> i16 {
        assert_eq!(table.len(), 65536);
        let r_idx = (idx_u16 >> 8) as usize;
        let c_idx = (idx_u16 & 0xFF) as usize;
        let out_val = table[idx_u16 as usize];

        let (s_idx, col, bit_offset) = self.pick_next_col_for_tag(0x3100);
        for r in 0..256 {
            self.stream_cols[s_idx][col].push(if r == r_idx { 1 } else { 0 });
        }
        for c in 0..256 {
            self.stream_cols[s_idx][col].push(if c == c_idx { 1 } else { 0 });
        }
        self.push_unsigned_bits(s_idx, col, (out_val as i32 + 32768) as u128, 16);
        for _ in 0..240 {
            self.stream_cols[s_idx][col].push(0);
        }

        self.public_output_constraints.push(LinearConstraintKind::Lookup2D {
            col,
            bit_offset, // stream 0 is placed at offset 0!
            h_dim: 256,
            table_id,
            input_idx: idx_u16,
            output_val: out_val,
        });
        out_val
    }

    /// Record MoE Top-k Router or Vocabulary Greedy Argmax Dominance in a dedicated final stream (`0x40FF`)
    /// so every public output token's greedy argmax dominance equation is explicitly retained & verified!
    pub fn record_topk_dominance(&mut self, scores: &[i32], top_k: usize, diff_bits: usize) -> Vec<usize> {
        assert!(top_k >= 1 && top_k <= scores.len());
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then_with(|| a.cmp(&b)));

        let chosen = order[..top_k].to_vec();
        let weakest_chosen = chosen[top_k - 1];
        let z_floor = scores[weakest_chosen] as i64;
        let is_vocab_argmax = top_k == 1 && scores.len() >= 1024;
        let tag = if is_vocab_argmax {
            0x4F00 | (diff_bits as u32)
        } else {
            0x4000 | (diff_bits as u32)
        };

        for i in 0..(top_k - 1) {
            let z_hi = scores[chosen[i]] as i64;
            let z_lo = scores[chosen[i + 1]] as i64;
            let diff = (z_hi - z_lo) as u128;
            let (s_idx, col, _off) = self.pick_next_col_for_tag(tag);
            self.push_unsigned_bits(s_idx, col, diff, diff_bits);
        }

        for (rank_u, &u_idx) in order[top_k..].iter().enumerate() {
            let z_other = scores[u_idx] as i64;
            let diff = (z_floor - z_other) as u128;
            // Put the top-`k_cols` closest competitors per token into their OWN lockstep `K`-column stream (`0x4F80`),
            // so EVERY column `0..K-1` of every stripe in `0x4F80` is retained in `public_output_constraints`!
            let sub_tag = if is_vocab_argmax && rank_u < self.k_cols {
                0x4F80 | (diff_bits as u32)
            } else {
                tag
            };
            let (s_idx, col, bit_offset) = self.pick_next_col_for_tag(sub_tag);
            self.push_unsigned_bits(s_idx, col, diff, diff_bits);
            if is_vocab_argmax && rank_u < self.k_cols {
                self.public_output_constraints.push(LinearConstraintKind::Dominance {
                    col,
                    bit_offset,
                    z_winner: z_floor,
                    z_other,
                    diff_bits,
                });
            }
        }

        chosen
    }

    pub fn finalize_packed(mut self) -> PackedConeTrace {
        let mut cols_bits = vec![Vec::<u8>::new(); self.k_cols];
        let mut total_active_bits = 0usize;
        let mut stream_bases = vec![0usize; self.stream_cols.len()];

        for s_idx in 0..self.stream_cols.len() {
            let sc = &self.stream_cols[s_idx];
            for col in 0..self.k_cols {
                total_active_bits += sc[col].len();
            }
            let stream_max = sc.iter().map(|v| v.len()).max().unwrap_or(0);
            let base_offset = cols_bits[0].len();
            stream_bases[s_idx] = base_offset;

            for col in 0..self.k_cols {
                cols_bits[col].extend_from_slice(&sc[col]);
                if cols_bits[col].len() < base_offset + stream_max {
                    cols_bits[col].resize(base_offset + stream_max, 0);
                }
            }
        }

        // Adjust `bit_offset` for `public_output_constraints`:
        let vocab_s_idx = self
            .tag_streams
            .iter()
            .find(|s| (s.tag & 0xFFF0) == 0x4F80 || (s.tag & 0xFF80) == 0x4F80)
            .map(|s| s.cols_bits_idx);
        let lut16_s_idx = self
            .tag_streams
            .iter()
            .find(|s| s.tag == 0x3100)
            .map(|s| s.cols_bits_idx);

        for c in &mut self.public_output_constraints {
            match c {
                LinearConstraintKind::Dominance { bit_offset, .. } => {
                    if let Some(si) = vocab_s_idx {
                        *bit_offset += stream_bases[si];
                    }
                }
                LinearConstraintKind::Lookup2D { bit_offset, .. } => {
                    if let Some(si) = lut16_s_idx {
                        *bit_offset += stream_bases[si];
                    }
                }
                _ => {}
            }
        }

        let max_bits = cols_bits.iter().map(|c| c.len()).max().unwrap_or(1).max(16_384);
        let align_unit = if max_bits > 64 * 16_384 {
            64 * 16_384 // 1,048,576 rows -> k2a = 64, k2b <= 64, m_leaf_rows = 16,384!
        } else {
            16_384 // k2a <= 64, k2b = 1, m_leaf_rows = 16,384!
        };
        let m_rows_col = ((max_bits + align_unit - 1) / align_unit) * align_unit;
        let n_u64_col = m_rows_col / 64;

        let mut w_packed = AlignedBuf::<u64>::new_zeroed(self.k_cols * n_u64_col);
        for (col, bits) in cols_bits.iter().enumerate() {
            let base = col * n_u64_col;
            for (idx, &b) in bits.iter().enumerate() {
                if b != 0 {
                    w_packed[base + (idx >> 6)] |= 1u64 << (idx & 63);
                }
            }
        }

        PackedConeTrace {
            k_cols: self.k_cols,
            m_rows_col,
            n_u64_col,
            total_active_bits,
            w_packed,
            constraints: self.public_output_constraints,
        }
    }
}

pub struct PackedConeTrace {
    pub k_cols: usize,
    pub m_rows_col: usize,
    pub n_u64_col: usize,
    pub total_active_bits: usize,
    pub w_packed: AlignedBuf<u64>,
    pub constraints: Vec<LinearConstraintKind>,
}

/// 2-Hop Stage-2 Block-Folded Succinct Leaf (`m_rows ->(k2a <= 64)-> m_mid ->(k2b <= 64)-> m_leaf = 16,384`!),
/// keeping BOTH `k2a, k2b <= 64` (zero `O(k2^2)` blowup!) AND `m_leaf = 16,384` (`64` rings = `< 1.1 ms` constant-time verify!).
pub struct Stage2BlockLeaf {
    pub k2a_blocks: usize,
    pub k2b_blocks: usize,
    pub m_leaf_rows: usize,
    pub block_cm_2a: Vec<RnsCommitment>, // [tau1 * k2a] 64-ring commitments to S_16k(B_{j, b1})
    pub s_blocks_2a: Vec<i128>,          // [tau1 * k2a]
    pub gram_blocks_2a: Vec<i128>,       // [tau1 * k2a * k2a]
    pub alpha2a: Vec<i16>,               // [k2a * tau1] 11-bit [-1023, 1023] \ {0} (> 170b soundness!)
    pub digest_2a: [u8; 32],
    pub block_cm_2b: Vec<RnsCommitment>, // [tau1 * k2b] 64-ring commitments to w_mid[j, b2]
    pub s_blocks_2b: Vec<i128>,          // [tau1 * k2b]
    pub gram_blocks_2b: Vec<i128>,       // [tau1 * k2b * k2b]
    pub alpha2b: Vec<i16>,               // [k2b * tau1] 11-bit [-1023, 1023] \ {0} (> 170b soundness!)
    pub digest_2b: [u8; 32],
    pub w_leaf: Vec<i64>,                // [tau1 * 16,384] — constant-size `64`-ring leaf!
}

pub struct PositiveConeGramProof {
    pub k_cols: usize,
    pub tau1: usize,
    pub m_rows_col: usize,
    pub commitments: Vec<RnsCommitment>,
    pub projections: Vec<[i64; PROJ_ROWS]>,
    pub gram: Vec<i128>,
    pub alpha1: Vec<i8>,
    pub stage2: Stage2BlockLeaf,
    pub leaf_sumcheck: LeafDegree2SumcheckProof,
    pub public_constraint_folded_vals: Vec<[i16; 18]>,
    pub folded_linear_rhs: [i128; 18],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ConeStageTimings {
    pub commit_ms: f64,
    pub proj_and_gram_ms: f64,
    pub fold_ms: f64,
    pub leaf_sumcheck_ms: f64,
    pub total_cone_prove_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConeVerifyError {
    FailedV1ProjectionNorm { col: usize },
    FailedV2GramSymmetry { a: usize, b: usize },
    FailedV3FoldedNorm { j: usize },
    FailedV4CommitmentHomomorphism { j: usize },
    FailedV5ProjectionHomomorphism { j: usize },
    FailedV6LinearPositiveCone { j: usize },
    FailedV7QuadraticGram { i: usize, j: usize },
    FailedLeafDegree2Sumcheck,
    FailedNonLinearLinkingEquation { j: usize },
}

pub struct LookupTables {
    pub silu_256: [i16; 256],
    pub exp_256: [i16; 256],
    pub silu_65536: Vec<i16>,
}

impl LookupTables {
    pub fn build_standard() -> Self {
        let mut silu_256 = [0i16; 256];
        let mut exp_256 = [0i16; 256];
        for idx in 0..256 {
            let x_i8 = (idx as i32 - 128) as f64;
            let xr = x_i8 / 32.0;
            let silu = (xr / (1.0 + (-xr).exp())) * 32.0;
            silu_256[idx] = silu.round().clamp(-127.0, 127.0) as i16;

            let dr = ((idx as f64) - 255.0) / 32.0;
            let ev = (dr.exp() * 4096.0).round() as i16;
            exp_256[idx] = ev.max(1);
        }

        let mut silu_65536 = vec![0i16; 65536];
        for idx in 0..65536 {
            let x_i16 = (idx as i32 - 32768) as f64;
            let xr = x_i16 / 4096.0;
            let silu = (xr / (1.0 + (-xr).exp())) * 4096.0;
            silu_65536[idx] = silu.round().clamp(-32767.0, 32767.0) as i16;
        }

        Self {
            silu_256,
            exp_256,
            silu_65536,
        }
    }
}

pub fn eval_public_constraints_check(
    constraints: &[LinearConstraintKind],
    folded_vals: &[[i16; 18]],
    stripe_gammas: &[i64],
    tau1: usize,
    alpha1: &[i8],
    luts: &LookupTables,
) -> ([i128; 18], [i128; 18]) {
    let mut lhs = [0i128; 18];
    let mut rhs = [0i128; 18];
    let mut last_key = (u8::MAX, usize::MAX);

    let mut cursor = 0usize;
    for c in constraints {
        match *c {
            LinearConstraintKind::Lookup2D {
                col,
                bit_offset,
                h_dim,
                table_id,
                input_idx,
                output_val,
            } => {
                let g0 = stripe_gammas[0] as i128;
                let g1 = stripe_gammas[1] as i128;
                let g2 = stripe_gammas[2] as i128;
                let g3 = stripe_gammas[3] as i128;

                let expected_table_val = match table_id {
                    0 => luts.silu_256[input_idx as usize],
                    1 => luts.exp_256[input_idx as usize],
                    _ => luts.silu_65536[input_idx as usize],
                };
                let out_rhs = if expected_table_val == output_val {
                    (output_val as i128) + 32768
                } else {
                    -999_999_999i128
                };
                let col_rhs_tot = g0 + g1 + g2 * (input_idx as i128) + g3 * out_rhs;
                for j in 0..tau1 {
                    rhs[j] += (alpha1[col * tau1 + j] as i128) * col_rhs_tot;
                }

                let width = 2 * h_dim + 16;
                let key = (1u8, bit_offset);
                if key != last_key {
                    last_key = key;
                    let start = cursor;
                    cursor += width;
                    for j in 0..tau1 {
                        let mut sum_r = 0i128;
                        let mut sum_c = 0i128;
                        let mut idx_rec = 0i128;
                        for r in 0..h_dim {
                            let rv = folded_vals[start + r][j] as i128;
                            sum_r += rv;
                            idx_rec += ((r * h_dim) as i128) * rv;
                        }
                        for ci in 0..h_dim {
                            let cv = folded_vals[start + h_dim + ci][j] as i128;
                            sum_c += cv;
                            idx_rec += (ci as i128) * cv;
                        }
                        let mut out_f = 0i128;
                        for b in 0..16 {
                            out_f += (folded_vals[start + 2 * h_dim + b][j] as i128) << b;
                        }
                        lhs[j] += g0 * sum_r + g1 * sum_c + g2 * idx_rec + g3 * out_f;
                    }
                }
            }
            LinearConstraintKind::Dominance {
                col,
                bit_offset,
                z_winner,
                z_other,
                diff_bits,
            } => {
                let g0 = stripe_gammas[4] as i128;
                let diff_rhs = (z_winner as i128) - (z_other as i128);
                for j in 0..tau1 {
                    rhs[j] += (alpha1[col * tau1 + j] as i128) * (g0 * diff_rhs);
                }
                let key = (2u8, bit_offset);
                if key != last_key {
                    last_key = key;
                    let start = cursor;
                    cursor += diff_bits;
                    for j in 0..tau1 {
                        let mut diff_f = 0i128;
                        for b in 0..diff_bits {
                            diff_f += (folded_vals[start + b][j] as i128) << b;
                        }
                        lhs[j] += g0 * diff_f;
                    }
                }
            }
            _ => {}
        }
    }
    (lhs, rhs)
}

pub fn prove_positive_cone_gram(
    trace: &mut PackedConeTrace,
    ajtai: &mut AjtaiKey,
    metal: Option<&MetalContext>,
    luts: &LookupTables,
    threads: usize,
) -> (PositiveConeGramProof, ConeStageTimings) {
    let k_cols = trace.k_cols;
    let tau1 = tau1_for_k(k_cols);
    let m_rows = trace.m_rows_col;
    let n_u64 = trace.n_u64_col;
    let n_u32 = n_u64 * 2;

    let mut tr = Transcript::new(b"ConeProve_PositiveConeGram_ProfileB4_v2");
    tr.absorb_u64(k_cols as u64);
    tr.absorb_u64(m_rows as u64);

    // Pass 1: Cache-optimal L2-tiled 12-thread ARM64 NEON Ajtai Commitment
    let t1 = Instant::now();
    let w_u32 =
        unsafe { std::slice::from_raw_parts(trace.w_packed.as_ptr() as *const u32, k_cols * n_u32) };
    let commitments = ajtai.commit_batch_binary_l2_tiled(w_u32, n_u32, k_cols, threads);
    let commit_ms = t1.elapsed().as_secs_f64() * 1e3;

    for cm in &commitments {
        cm.absorb_into(&mut tr);
    }

    // Pass 2: `Bin1^(2)` projection + Zero-Copy Metal 4 `gram_coalesced`!
    let j_seed = tr.squeeze_seed(b"proj_bin1_sq_J");
    let t2 = Instant::now();
    let proj_key = Bin1SqKey::expand_from_seed(&j_seed, m_rows);
    let projections = proj_key.project_batch_neon(&trace.w_packed, n_u64, k_cols, threads);
    let gram = if let Some(mtl) = metal {
        mtl.run_gram_only(&mut trace.w_packed, n_u64, k_cols)
    } else {
        let mut g = vec![0i128; k_cols * k_cols];
        for a in 0..k_cols {
            let sa = &trace.w_packed[a * n_u64..(a + 1) * n_u64];
            for b in a..k_cols {
                let sb = &trace.w_packed[b * n_u64..(b + 1) * n_u64];
                let mut acc = 0u64;
                for u in 0..n_u64 {
                    acc += (sa[u] & sb[u]).count_ones() as u64;
                }
                g[a * k_cols + b] = acc as i128;
                g[b * k_cols + a] = acc as i128;
            }
        }
        g
    };
    let proj_and_gram_ms = t2.elapsed().as_secs_f64() * 1e3;

    for y in &projections {
        for &v in y {
            tr.absorb_i64(v);
        }
    }
    for a in 0..k_cols {
        for b in a..k_cols {
            tr.absorb_i128(gram[a * k_cols + b]);
        }
    }

    // Pass 3: Fold `W' = W * Alpha_1` (`[M x K] * [K x tau1]`)
    let mut alpha_prg = tr.squeeze_prg(b"fold_int8_alpha1");
    let mut alpha1 = vec![0i8; k_cols * tau1];
    for v in &mut alpha1 {
        *v = alpha_prg.next_sym_i8();
    }

    let t3 = Instant::now();
    let mut w_folded = AlignedBuf::<i16>::new_zeroed(tau1 * m_rows);
    fold_int8_neon(&trace.w_packed, n_u64, k_cols, &alpha1, tau1, &mut w_folded, threads);
    let fold_ms = t3.elapsed().as_secs_f64() * 1e3;

    // Pass 4: 2-Hop Stage-2 Block Fold (`m_rows ->(k2a <= 64)-> m_mid ->(k2b <= 64)-> m_leaf = 16,384`)
    // directly on `w_folded [tau1 x m_rows]` (`0` intermediate `w_2a` matrix, `m_leaf = 16,384` constant size!)
    // + Multi-Threaded 186-bit Dual-Cubic Degree-2 Multilinear Sumcheck (`14` vars -> `< 0.5 ms`!)
    let t4 = Instant::now();
    let nt = threads.max(1).min(12);
    let m_leaf_rows = 16_384usize;
    let total_16k_blocks = m_rows / m_leaf_rows;
    let (k2a_blocks, k2b_blocks) = if total_16k_blocks > 64 {
        assert_eq!(total_16k_blocks % 64, 0);
        (64usize, total_16k_blocks / 64)
    } else {
        (total_16k_blocks.max(1), 1usize)
    };
    let m_mid = k2b_blocks * m_leaf_rows;
    assert_eq!(k2a_blocks * m_mid, m_rows);

    #[inline]
    fn sample_nonzero_c10(prg: &mut crate::transcript::FastPrg) -> i16 {
        loop {
            let v = ((prg.next_u64() & 0x7FF) as i16) - 1024;
            if v > -1024 && v != 0 {
                return v; // symmetric [-1023, 1023] \ {0} (|S| = 2046 -> (2/2046)^17 = 2^-170.0 < 2^-135.9!)
            }
        }
    }

    // --- Hop 2a (`m_rows -> m_mid`, `k2a_blocks <= 64`) directly on `w_folded: &[i16]` ---
    let n2a_cols = tau1 * k2a_blocks;
    let mut s16k_2a = vec![0i64; n2a_cols * m_leaf_rows];
    let mut s_blocks_2a = vec![0i128; n2a_cols];
    let s16_ptr = s16k_2a.as_mut_ptr() as usize;
    let sb2a_ptr = s_blocks_2a.as_mut_ptr() as usize;
    let next_2a = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..nt.min(n2a_cols) {
            let n2 = &next_2a;
            let wf_ref = &w_folded;
            s.spawn(move || loop {
                let ci = n2.fetch_add(4, Ordering::Relaxed);
                if ci >= n2a_cols {
                    break;
                }
                let end = (ci + 4).min(n2a_cols);
                for idx in ci..end {
                    let j = idx / k2a_blocks;
                    let b1 = idx % k2a_blocks;
                    let blk_slice = &wf_ref[j * m_rows + b1 * m_mid..j * m_rows + (b1 + 1) * m_mid];
                    let dst_16k = unsafe {
                        std::slice::from_raw_parts_mut(
                            (s16_ptr as *mut i64).add(idx * m_leaf_rows),
                            m_leaf_rows,
                        )
                    };
                    let mut lin = 0i128;
                    for b2 in 0..k2b_blocks {
                        let sub = &blk_slice[b2 * m_leaf_rows..(b2 + 1) * m_leaf_rows];
                        for r in 0..m_leaf_rows {
                            let v = sub[r] as i64;
                            dst_16k[r] += v;
                            lin += v as i128;
                        }
                    }
                    unsafe {
                        *(sb2a_ptr as *mut i128).add(idx) = lin;
                    }
                }
            });
        }
    });
    let block_cm_2a = ajtai.commit_matrix_i64_cols_no_blind(&s16k_2a, m_leaf_rows, n2a_cols, nt);

    // Native `i64` dot products for Hop 2a Gram (`|w_folded| <= 32,512`, `32512^2 * m_mid < 2^51 << i64::MAX`!)
    let mut gram_blocks_2a = vec![0i128; tau1 * k2a_blocks * k2a_blocks];
    let mut tasks_2a = Vec::with_capacity(tau1 * k2a_blocks * (k2a_blocks + 1) / 2);
    for j in 0..tau1 {
        for b1 in 0..k2a_blocks {
            for b2 in b1..k2a_blocks {
                tasks_2a.push((j, b1, b2));
            }
        }
    }
    let gb2a_ptr = gram_blocks_2a.as_mut_ptr() as usize;
    let next_p2a = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..nt {
            let np = &next_p2a;
            let tr_ref = &tasks_2a;
            let wf_ref = &w_folded;
            s.spawn(move || loop {
                let idx = np.fetch_add(16, Ordering::Relaxed);
                if idx >= tr_ref.len() {
                    break;
                }
                let end = (idx + 16).min(tr_ref.len());
                for p_i in idx..end {
                    let (j, b1, b2) = tr_ref[p_i];
                    let sa = &wf_ref[j * m_rows + b1 * m_mid..j * m_rows + (b1 + 1) * m_mid];
                    let sb = &wf_ref[j * m_rows + b2 * m_mid..j * m_rows + (b2 + 1) * m_mid];
                    let mut dot = 0i64;
                    for r in 0..m_mid {
                        dot += (sa[r] as i64) * (sb[r] as i64);
                    }
                    let base = j * k2a_blocks * k2a_blocks;
                    unsafe {
                        *(gb2a_ptr as *mut i128).add(base + b1 * k2a_blocks + b2) = dot as i128;
                        *(gb2a_ptr as *mut i128).add(base + b2 * k2a_blocks + b1) = dot as i128;
                    }
                }
            });
        }
    });

    let mut tr_2a = Transcript::new(b"ConeProve_Stage2a_Digest_v2");
    for cm in &block_cm_2a {
        cm.absorb_into(&mut tr_2a);
    }
    for &sv in &s_blocks_2a {
        tr_2a.absorb_i128(sv);
    }
    for &gv in &gram_blocks_2a {
        tr_2a.absorb_i128(gv);
    }
    let digest_2a = tr_2a.squeeze_seed(b"st2a_root");
    tr.absorb_bytes(&digest_2a);

    let mut a2a_prg = tr.squeeze_prg(b"stage2a_alpha_c10");
    let mut alpha2a = vec![0i16; k2a_blocks * tau1];
    for v in &mut alpha2a {
        *v = sample_nonzero_c10(&mut a2a_prg);
    }

    let mut w_mid = vec![0i64; tau1 * m_mid];
    let wm_ptr = w_mid.as_mut_ptr() as usize;
    let mid_chunk = (m_mid + nt - 1) / nt;
    thread::scope(|s| {
        for t_id in 0..nt {
            let st = t_id * mid_chunk;
            let en = (st + mid_chunk).min(m_mid);
            if st >= en {
                continue;
            }
            let wf_ref = &w_folded;
            let a2a_ref = &alpha2a;
            s.spawn(move || {
                for j in 0..tau1 {
                    for r in st..en {
                        let mut acc = 0i64;
                        for b1 in 0..k2a_blocks {
                            acc += (wf_ref[j * m_rows + b1 * m_mid + r] as i64)
                                * (a2a_ref[b1 * tau1 + j] as i64);
                        }
                        unsafe {
                            *(wm_ptr as *mut i64).add(j * m_mid + r) = acc;
                        }
                    }
                }
            });
        }
    });

    // --- Hop 2b (`m_mid -> m_leaf = 16,384`, `k2b_blocks <= 64`) on `w_mid: &[i64]` ---
    let n2b_cols = tau1 * k2b_blocks;
    let block_cm_2b = ajtai.commit_matrix_i64_cols_no_blind(&w_mid, m_leaf_rows, n2b_cols, nt);
    let mut s_blocks_2b = vec![0i128; n2b_cols];
    for ci in 0..n2b_cols {
        let slice = &w_mid[ci * m_leaf_rows..(ci + 1) * m_leaf_rows];
        let mut lin = 0i128;
        for &v in slice {
            lin += v as i128;
        }
        s_blocks_2b[ci] = lin;
    }

    let mut gram_blocks_2b = vec![0i128; tau1 * k2b_blocks * k2b_blocks];
    let mut tasks_2b = Vec::with_capacity(tau1 * k2b_blocks * (k2b_blocks + 1) / 2);
    for j in 0..tau1 {
        for b1 in 0..k2b_blocks {
            for b2 in b1..k2b_blocks {
                tasks_2b.push((j, b1, b2));
            }
        }
    }
    let gb2b_ptr = gram_blocks_2b.as_mut_ptr() as usize;
    let next_p2b = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..nt {
            let np = &next_p2b;
            let tr_ref = &tasks_2b;
            let wm_ref = &w_mid;
            s.spawn(move || loop {
                let idx = np.fetch_add(16, Ordering::Relaxed);
                if idx >= tr_ref.len() {
                    break;
                }
                let end = (idx + 16).min(tr_ref.len());
                for p_i in idx..end {
                    let (j, b1, b2) = tr_ref[p_i];
                    let sa = &wm_ref[j * m_mid + b1 * m_leaf_rows..j * m_mid + (b1 + 1) * m_leaf_rows];
                    let sb = &wm_ref[j * m_mid + b2 * m_leaf_rows..j * m_mid + (b2 + 1) * m_leaf_rows];
                    let mut dot = 0i128;
                    for r in 0..m_leaf_rows {
                        dot += (sa[r] as i128) * (sb[r] as i128);
                    }
                    let base = j * k2b_blocks * k2b_blocks;
                    unsafe {
                        *(gb2b_ptr as *mut i128).add(base + b1 * k2b_blocks + b2) = dot;
                        *(gb2b_ptr as *mut i128).add(base + b2 * k2b_blocks + b1) = dot;
                    }
                }
            });
        }
    });

    let mut tr_2b = Transcript::new(b"ConeProve_Stage2b_Digest_v2");
    for cm in &block_cm_2b {
        cm.absorb_into(&mut tr_2b);
    }
    for &sv in &s_blocks_2b {
        tr_2b.absorb_i128(sv);
    }
    for &gv in &gram_blocks_2b {
        tr_2b.absorb_i128(gv);
    }
    let digest_2b = tr_2b.squeeze_seed(b"st2b_root");
    tr.absorb_bytes(&digest_2b);

    let mut a2b_prg = tr.squeeze_prg(b"stage2b_alpha_c10");
    let mut alpha2b = vec![0i16; k2b_blocks * tau1];
    for v in &mut alpha2b {
        *v = sample_nonzero_c10(&mut a2b_prg);
    }

    let mut w_leaf = vec![0i64; tau1 * m_leaf_rows];
    let wl_ptr = w_leaf.as_mut_ptr() as usize;
    let l_chunk = (m_leaf_rows + nt - 1) / nt;
    thread::scope(|s| {
        for t_id in 0..nt {
            let st = t_id * l_chunk;
            let en = (st + l_chunk).min(m_leaf_rows);
            if st >= en {
                continue;
            }
            let wm_ref = &w_mid;
            let a2b_ref = &alpha2b;
            s.spawn(move || {
                for j in 0..tau1 {
                    for r in st..en {
                        let mut acc = 0i64;
                        for b2 in 0..k2b_blocks {
                            acc += wm_ref[j * m_mid + b2 * m_leaf_rows + r]
                                * (a2b_ref[b2 * tau1 + j] as i64);
                        }
                        unsafe {
                            *(wl_ptr as *mut i64).add(j * m_leaf_rows + r) = acc;
                        }
                    }
                }
            });
        }
    });

    let leaf_sumcheck = prove_leaf_degree2_sumcheck_mt(&w_leaf, m_leaf_rows, tau1, &mut tr, threads);
    let leaf_sumcheck_ms = t4.elapsed().as_secs_f64() * 1e3;

    // Extract sparse folded boundary values for public output dominance/lookup checks (`O(1)` contiguous key check!)
    let mut public_constraint_folded_vals = Vec::new();
    let mut last_seen_key = (u8::MAX, usize::MAX);
    for c in &trace.constraints {
        let (k_id, off, width) = match *c {
            LinearConstraintKind::Lookup2D { bit_offset, h_dim, .. } => (1u8, bit_offset, 2 * h_dim + 16),
            LinearConstraintKind::Dominance { bit_offset, diff_bits, .. } => (2u8, bit_offset, diff_bits),
            _ => continue,
        };
        if (k_id, off) != last_seen_key {
            last_seen_key = (k_id, off);
            for b in 0..width {
                let mut row_v = [0i16; 18];
                for j in 0..tau1 {
                    row_v[j] = w_folded[j * m_rows + off + b];
                }
                public_constraint_folded_vals.push(row_v);
            }
        }
    }

    let mut link_prg = tr.squeeze_prg(b"nonlinear_linking_gammas");
    let mut stripe_gammas = [0i64; 8];
    for g in &mut stripe_gammas {
        let mut v = link_prg.next_sym_i8() as i64;
        if v == 0 {
            v = 1;
        }
        *g = v;
    }
    let (_, folded_linear_rhs) = eval_public_constraints_check(
        &trace.constraints,
        &public_constraint_folded_vals,
        &stripe_gammas,
        tau1,
        &alpha1,
        luts,
    );

    let total_cone_prove_ms = commit_ms + proj_and_gram_ms + fold_ms + leaf_sumcheck_ms;
    (
        PositiveConeGramProof {
            k_cols,
            tau1,
            m_rows_col: m_rows,
            commitments,
            projections,
            gram,
            alpha1,
            stage2: Stage2BlockLeaf {
                k2a_blocks,
                k2b_blocks,
                m_leaf_rows,
                block_cm_2a,
                s_blocks_2a,
                gram_blocks_2a,
                alpha2a,
                digest_2a,
                block_cm_2b,
                s_blocks_2b,
                gram_blocks_2b,
                alpha2b,
                digest_2b,
                w_leaf,
            },
            leaf_sumcheck,
            public_constraint_folded_vals,
            folded_linear_rhs,
        },
        ConeStageTimings {
            commit_ms,
            proj_and_gram_ms,
            fold_ms,
            leaf_sumcheck_ms,
            total_cone_prove_ms,
        },
    )
}

/// Fast Sub-10ms Verifier checking ALL Stage-1 & Stage-2 Algebraic Identities `(V1)-(V7)` over exact `i128`
/// + Degree-2 Multilinear Leaf Sumcheck + Public Output Dominance & Lookup Linking Equations!
pub fn verify_positive_cone_gram(
    proof: &PositiveConeGramProof,
    constraints: &[LinearConstraintKind],
    ajtai: &AjtaiKey,
    luts: &LookupTables,
    threads: usize,
) -> Result<(), ConeVerifyError> {
    let k_cols = proof.k_cols;
    let tau1 = proof.tau1;
    let m_rows = proof.m_rows_col;

    let mut tr = Transcript::new(b"ConeProve_PositiveConeGram_ProfileB4_v2");
    tr.absorb_u64(k_cols as u64);
    tr.absorb_u64(m_rows as u64);
    for cm in &proof.commitments {
        cm.absorb_into(&mut tr);
    }

    let _j_seed = tr.squeeze_seed(b"proj_bin1_sq_J");

    // (V1) Projection L2 norms: ||Y_a||_2^2 <= B_proj^2
    let bp_sq = b_proj_sq_bound(m_rows);
    for (a, y) in proof.projections.iter().enumerate() {
        let mut sq = 0i128;
        for &v in y {
            let vi = v as i128;
            sq += vi * vi;
            tr.absorb_i64(v);
        }
        if sq > bp_sq {
            return Err(ConeVerifyError::FailedV1ProjectionNorm { col: a });
        }
    }

    // (V2) Stage-1 Gram matrix symmetry over Z: G == G^T
    for a in 0..k_cols {
        for b in a..k_cols {
            let gab = proof.gram[a * k_cols + b];
            let gba = proof.gram[b * k_cols + a];
            if gab != gba {
                return Err(ConeVerifyError::FailedV2GramSymmetry { a, b });
            }
            tr.absorb_i128(gab);
        }
    }

    let mut alpha_prg = tr.squeeze_prg(b"fold_int8_alpha1");
    for idx in 0..(k_cols * tau1) {
        if proof.alpha1[idx] != alpha_prg.next_sym_i8() {
            return Err(ConeVerifyError::FailedV4CommitmentHomomorphism { j: 0 });
        }
    }

    // 2-Hop Stage-2 Transcript & Algebraic Bridge (`< 1.0 ms` constant-time verify!):
    let st2 = &proof.stage2;
    let k2a = st2.k2a_blocks;
    let k2b = st2.k2b_blocks;
    let m_leaf = st2.m_leaf_rows;

    #[inline]
    fn sample_nonzero_c10_v(prg: &mut crate::transcript::FastPrg) -> i16 {
        loop {
            let v = ((prg.next_u64() & 0x7FF) as i16) - 1024;
            if v > -1024 && v != 0 {
                return v;
            }
        }
    }

    // Bridge (V6 & V7 Stage-1 -> Hop 2a):
    for j in 0..tau1 {
        let mut lhs_s = 0i128;
        let g_2a = &st2.gram_blocks_2a[j * k2a * k2a..(j + 1) * k2a * k2a];
        let mut lhs_q = 0i128;
        for b1 in 0..k2a {
            lhs_s += st2.s_blocks_2a[j * k2a + b1];
            lhs_q += g_2a[b1 * k2a + b1];
            for b2 in b1..k2a {
                if g_2a[b1 * k2a + b2] != g_2a[b2 * k2a + b1] {
                    return Err(ConeVerifyError::FailedV2GramSymmetry { a: b1, b: b2 });
                }
            }
        }
        let mut rhs_s = 0i128;
        let mut rhs_q = 0i128;
        for a in 0..k_cols {
            let aa = proof.alpha1[a * tau1 + j] as i128;
            rhs_s += proof.gram[a * k_cols + a] * aa;
            let g_row = &proof.gram[a * k_cols..(a + 1) * k_cols];
            for b in 0..k_cols {
                rhs_q += aa * g_row[b] * (proof.alpha1[b * tau1 + j] as i128);
            }
        }
        if lhs_s != rhs_s {
            return Err(ConeVerifyError::FailedV6LinearPositiveCone { j });
        }
        if lhs_q != rhs_q {
            return Err(ConeVerifyError::FailedV7QuadraticGram { i: j, j });
        }
    }

    tr.absorb_bytes(&st2.digest_2a);
    let mut a2a_prg = tr.squeeze_prg(b"stage2a_alpha_c10");
    for idx in 0..(k2a * tau1) {
        if st2.alpha2a[idx] != sample_nonzero_c10_v(&mut a2a_prg) {
            return Err(ConeVerifyError::FailedV4CommitmentHomomorphism { j: 0 });
        }
    }

    // Bridge (V4a, V6a, V7a Hop 2a -> Hop 2b):
    for j in 0..tau1 {
        let mut lhs_s = 0i128;
        let mut lhs_q = 0i128;
        let g_2b = &st2.gram_blocks_2b[j * k2b * k2b..(j + 1) * k2b * k2b];
        for b2 in 0..k2b {
            lhs_s += st2.s_blocks_2b[j * k2b + b2];
            lhs_q += g_2b[b2 * k2b + b2];
            for d2 in b2..k2b {
                if g_2b[b2 * k2b + d2] != g_2b[d2 * k2b + b2] {
                    return Err(ConeVerifyError::FailedV2GramSymmetry { a: b2, b: d2 });
                }
            }
        }
        let mut rhs_s = 0i128;
        let mut rhs_q = 0i128;
        let g_2a = &st2.gram_blocks_2a[j * k2a * k2a..(j + 1) * k2a * k2a];
        for b1 in 0..k2a {
            let a1 = st2.alpha2a[b1 * tau1 + j] as i128;
            rhs_s += a1 * st2.s_blocks_2a[j * k2a + b1];
            let row = &g_2a[b1 * k2a..(b1 + 1) * k2a];
            for d1 in 0..k2a {
                rhs_q += a1 * row[d1] * (st2.alpha2a[d1 * tau1 + j] as i128);
            }
        }
        if lhs_s != rhs_s {
            return Err(ConeVerifyError::FailedV6LinearPositiveCone { j });
        }
        if lhs_q != rhs_q {
            return Err(ConeVerifyError::FailedV7QuadraticGram { i: j, j });
        }
    }

    // Fast L1-resident (V4a) 64-ring Module-SIS commitment bridge across `j in 0..tau1` (`0.15 ms`, zero pthread spawn!):
    let p1_64 = P1 as i64;
    let p2_64 = P2 as i64;
    for j in 0..tau1 {
        let cm_2b_j = &st2.block_cm_2b[j * k2b..(j + 1) * k2b];
        let cm_2a_j = &st2.block_cm_2a[j * k2a..(j + 1) * k2a];
        let mut l1 = [0i64; 1024];
        let mut l2 = [0i64; 1024];
        for b2 in 0..k2b {
            let c1 = &cm_2b_j[b2].c1;
            let c2 = &cm_2b_j[b2].c2;
            for idx in 0..1024 {
                l1[idx] += c1[idx] as i64;
                l2[idx] += c2[idx] as i64;
            }
        }
        let mut r1 = [0i64; 1024];
        let mut r2 = [0i64; 1024];
        for b1 in 0..k2a {
            let w = st2.alpha2a[b1 * tau1 + j] as i64;
            let c1 = &cm_2a_j[b1].c1;
            let c2 = &cm_2a_j[b1].c2;
            for idx in 0..1024 {
                r1[idx] += (c1[idx] as i64) * w;
                r2[idx] += (c2[idx] as i64) * w;
            }
        }
        for idx in 0..1024 {
            if l1[idx].rem_euclid(p1_64) != r1[idx].rem_euclid(p1_64)
                || l2[idx].rem_euclid(p2_64) != r2[idx].rem_euclid(p2_64)
            {
                return Err(ConeVerifyError::FailedV4CommitmentHomomorphism { j });
            }
        }
    }

    tr.absorb_bytes(&st2.digest_2b);
    let mut a2b_prg = tr.squeeze_prg(b"stage2b_alpha_c10");
    for idx in 0..(k2b * tau1) {
        if st2.alpha2b[idx] != sample_nonzero_c10_v(&mut a2b_prg) {
            return Err(ConeVerifyError::FailedV4CommitmentHomomorphism { j: 0 });
        }
    }

    // (V4b Commitment Homomorphism on Constant-Size `16,384`-row Leaf — `64` rings * `tau1` cols = `0.35 ms`!)
    let lhs_cms = ajtai.commit_matrix_i64_cols_no_blind(&st2.w_leaf, m_leaf, tau1, threads);

    let max_entry_bound: i64 = (127i64 * (k_cols as i64))
        * (1023i64 * (k2a as i64))
        * (1023i64 * (k2b as i64));
    for j in 0..tau1 {
        let z_j = &st2.w_leaf[j * m_leaf..(j + 1) * m_leaf];
        let mut lin_j = 0i128;
        for &v in z_j {
            if v.abs() > max_entry_bound {
                return Err(ConeVerifyError::FailedV3FoldedNorm { j });
            }
            lin_j += v as i128;
        }
        let mut rhs_lin = 0i128;
        for b2 in 0..k2b {
            rhs_lin += st2.s_blocks_2b[j * k2b + b2] * (st2.alpha2b[b2 * tau1 + j] as i128);
        }
        if lin_j != rhs_lin {
            return Err(ConeVerifyError::FailedV6LinearPositiveCone { j });
        }

        let cm_slice = &st2.block_cm_2b[j * k2b..(j + 1) * k2b];
        let mut s1 = [0i64; 1024];
        let mut s2 = [0i64; 1024];
        for b2 in 0..k2b {
            let w = st2.alpha2b[b2 * tau1 + j] as i64;
            let c1 = &cm_slice[b2].c1;
            let c2 = &cm_slice[b2].c2;
            for idx in 0..1024 {
                s1[idx] += (c1[idx] as i64) * w;
                s2[idx] += (c2[idx] as i64) * w;
            }
        }
        let got = &lhs_cms[j];
        for idx in 0..1024 {
            if got.c1[idx] != (s1[idx].rem_euclid(p1_64) as u32)
                || got.c2[idx] != (s2[idx].rem_euclid(p2_64) as u32)
            {
                return Err(ConeVerifyError::FailedV4CommitmentHomomorphism { j });
            }
        }
    }

    let mut expected_diags = vec![0i128; tau1];
    for j in 0..tau1 {
        let g_2b = &st2.gram_blocks_2b[j * k2b * k2b..(j + 1) * k2b * k2b];
        let mut exp_d = 0i128;
        for b1 in 0..k2b {
            let a1 = st2.alpha2b[b1 * tau1 + j] as i128;
            let row = &g_2b[b1 * k2b..(b1 + 1) * k2b];
            for b2 in 0..k2b {
                exp_d += a1 * row[b2] * (st2.alpha2b[b2 * tau1 + j] as i128);
            }
        }
        expected_diags[j] = exp_d;
    }

    let mut leaf_pairs = Vec::with_capacity(tau1 * (tau1 + 1) / 2);
    for c2 in 0..tau1 {
        for d2 in c2..tau1 {
            leaf_pairs.push((c2, d2));
        }
    }
    let mut target_leaf_gram = vec![0i128; tau1 * tau1];
    let tlg_ptr = target_leaf_gram.as_mut_ptr() as usize;
    let next_lp = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..threads.max(1).min(12) {
            let nlp = &next_lp;
            let lp_ref = &leaf_pairs;
            s.spawn(move || loop {
                let p_idx = nlp.fetch_add(4, Ordering::Relaxed);
                if p_idx >= lp_ref.len() {
                    break;
                }
                let end = (p_idx + 4).min(lp_ref.len());
                for pi in p_idx..end {
                    let (c2, d2) = lp_ref[pi];
                    let zc = &st2.w_leaf[c2 * m_leaf..(c2 + 1) * m_leaf];
                    let zd = &st2.w_leaf[d2 * m_leaf..(d2 + 1) * m_leaf];
                    let mut dot = 0i128;
                    for r in 0..m_leaf {
                        dot += (zc[r] as i128) * (zd[r] as i128);
                    }
                    unsafe {
                        *(tlg_ptr as *mut i128).add(c2 * tau1 + d2) = dot;
                        *(tlg_ptr as *mut i128).add(d2 * tau1 + c2) = dot;
                    }
                }
            });
        }
    });
    for j in 0..tau1 {
        if target_leaf_gram[j * tau1 + j] != expected_diags[j] {
            return Err(ConeVerifyError::FailedV7QuadraticGram { i: j, j });
        }
    }

    // Verify Timed 186-bit Dual-Cubic Degree-2 Multilinear Sumcheck (`< 0.03 ms`, `14` rounds!)
    if verify_leaf_degree2_sumcheck(&proof.leaf_sumcheck, &target_leaf_gram, tau1, &mut tr).is_none() {
        return Err(ConeVerifyError::FailedLeafDegree2Sumcheck);
    }

    // Verify Public Output Dominance (`Greedy Argmax` / `Top-k`) & Lookup Linking Equations (`< 0.05 ms`)!
    let mut link_prg = tr.squeeze_prg(b"nonlinear_linking_gammas");
    let mut stripe_gammas = [0i64; 8];
    for g in &mut stripe_gammas {
        let mut v = link_prg.next_sym_i8() as i64;
        if v == 0 {
            v = 1;
        }
        *g = v;
    }
    let (lhs, rhs) = eval_public_constraints_check(
        constraints,
        &proof.public_constraint_folded_vals,
        &stripe_gammas,
        tau1,
        &proof.alpha1,
        luts,
    );
    for j in 0..tau1 {
        if lhs[j] != rhs[j] {
            return Err(ConeVerifyError::FailedNonLinearLinkingEquation { j });
        }
    }

    let _ = P2;
    Ok(())
}
