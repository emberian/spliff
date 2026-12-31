//! Transpose the per-bucket check onto signed bit ports of the linked
//! witness. This opens the actual integer folds without publishing them.
//! The independent mixture claim uses the same down-projection ports.
use super::*;
use spliff_core::{field::signed60, Transcript, E4};
use spliff_verify::links::{
    fold::{alpha, TAU},
    protocol::{Projection, SignedColumn},
};

struct Bucket {
    layer: usize,
    expert: usize,
    scale: E4,
    seed: [u8; 32],
}

struct Projected {
    v: Vec<E4>,
    r: Vec<E4>,
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_os = "macos", target_arch = "aarch64")
))]
fn transpose(w: &[i8], r: &[E4], width: usize) -> Vec<E4> {
    use spliff_cpu::freivalds::{input_major, WeightFold};
    let mut columns = vec![0; w.len()];
    input_major(w, width, &mut columns);
    WeightFold::new(r).apply(&columns)
}

// A PM60 limb fits in four 15-bit digits. Two adjacent rows share one
// SIMD dot instruction per limb. The authenticated integer key bounds
// every signed weight by 31, so even 2048 * 31 * 32767 fits in i32.
#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
fn transpose(w: &[i8], r: &[E4], width: usize) -> Vec<E4> {
    #[cfg(target_arch = "wasm32")]
    use core::arch::wasm32::*;
    #[cfg(target_arch = "wasm64")]
    use core::arch::wasm64::*;

    assert!(r.len() <= 2048 && r.len().is_multiple_of(2) && w.len() == r.len() * width);
    let pairs: Vec<[v128; 4]> = r
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            std::array::from_fn(|limb| {
                let digits: [i16; 8] = std::array::from_fn(|i| {
                    ((pair[i % 2].0[limb] >> (15 * (i / 2))) & 32767) as i16
                });
                let [a, b, c, d, e, f, g, h] = digits;
                i16x8(a, b, c, d, e, f, g, h)
            })
        })
        .collect();
    let mut out = vec![E4::ZERO; width];
    for (block, cols) in out.chunks_mut(128).enumerate() {
        let mut sums = [[i32x4_splat(0); 4]; 128];
        for (row, coeff) in w.chunks_exact(2 * width).zip(&pairs) {
            let (a, b) = row.split_at(width);
            let first = block * 128;
            for (i, sum) in sums[..cols.len()].iter_mut().enumerate() {
                let x = (a[first + i] as u16 as i32) | ((b[first + i] as i32) << 16);
                let x = i32x4_splat(x);
                for j in 0..4 {
                    sum[j] = i32x4_add(sum[j], i32x4_dot_i16x8(x, coeff[j]));
                }
            }
        }
        for (dst, sum) in cols.iter_mut().zip(sums) {
            *dst = E4(sum.map(|v| {
                let a = i128::from(i32x4_extract_lane::<0>(v));
                let b = i128::from(i32x4_extract_lane::<1>(v));
                let c = i128::from(i32x4_extract_lane::<2>(v));
                let d = i128::from(i32x4_extract_lane::<3>(v));
                signed60(a + (b << 15) + (c << 30) + (d << 45))
            }));
        }
    }
    out
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_family = "wasm", target_feature = "simd128")
)))]
fn transpose(w: &[i8], r: &[E4], width: usize) -> Vec<E4> {
    // At most 2048 signed six-bit products per limb. Reduce once per input.
    let mut v = vec![[0i128; 4]; width];
    for (row, c) in w.chunks_exact(width).zip(r) {
        for (a, &x) in v.iter_mut().zip(row) {
            for (limb, &k) in a.iter_mut().zip(&c.0) {
                *limb += i128::from(k) * i128::from(x);
            }
        }
    }
    v.into_iter().map(|a| E4(a.map(signed60))).collect()
}

impl Bucket {
    fn project(&self, bank: &dyn Matrices) -> Result<Projected> {
        let w = matrix(bank, self.layer, self.expert)?;
        let mut tr = Transcript::new(&self.seed, &model_digest());
        let rows = if self.expert == ROUTER {
            EXPERTS
        } else {
            OUTPUTS
        };
        let r: Vec<_> = (0..rows).map(|_| tr.draw_e4(b"qwen4/R")).collect();
        let v = if self.expert == ROUTER {
            transpose(&w, &r, HIDDEN)
        } else {
            let (gu, down) = w.split_at(2 * INTER * HIDDEN);
            let mut v = transpose(gu, &r[..2 * INTER], HIDDEN);
            v.extend(transpose(down, &r[2 * INTER..], INTER));
            v
        };
        Ok(Projected { v, r })
    }
}

pub(super) struct Ports<'a> {
    pub plan: &'a Plan,
    bank: &'a dyn Matrices,
    // Reuse the public transpose only for the same challenge and key.
    cached: OnceLock<([u8; 32], Vec<Projected>)>,
}

impl<'a> Ports<'a> {
    pub fn new(plan: &'a Plan, bank: &'a dyn Matrices) -> Self {
        Self {
            plan,
            bank,
            cached: OnceLock::new(),
        }
    }
}

fn columns(table: usize, n: usize, inputs: usize, outputs: usize) -> Vec<SignedColumn> {
    (0..inputs + outputs)
        .map(|i| {
            let (wire, bits) = if i < inputs {
                (X as usize + 8 * i, 8)
            } else {
                (X as usize + 8 * inputs + 24 * (i - inputs), 24)
            };
            SignedColumn {
                table,
                wire,
                bits,
                weights: vec![E4::ZERO; n],
            }
        })
        .collect()
}

impl Projection for Ports<'_> {
    fn columns(&self) -> usize {
        HIDDEN + EXPERTS + HIDDEN + INTER + OUTPUTS
    }

    fn wide_panels(&self) -> bool {
        circuit::wide_panels(self.plan.tokens.len())
    }

    fn draw(&self, tr: &mut Transcript) -> Option<(Vec<SignedColumn>, E4)> {
        let seed = tr.squeeze_digest(b"qwen4/ports/v1");
        let mut coins = Transcript::new(&seed, &model_digest());
        let gamma = coins.draw_e4(b"qwen4/bucket");
        let mut power = E4::ONE;
        let mut jobs = vec![];
        for (l, b) in self.plan.buckets.iter().enumerate() {
            for e in std::iter::once(ROUTER).chain(0..=SHARED) {
                if e != ROUTER && b.range(e).is_empty() {
                    continue;
                }
                jobs.push(Bucket {
                    layer: l,
                    expert: e,
                    scale: power,
                    seed: coins.squeeze_digest(b"qwen4/matrix"),
                });
                power = power.mul(gamma);
            }
        }
        if self.cached.get().is_none() {
            #[cfg(not(target_family = "wasm"))]
            let iter = jobs.par_iter();
            #[cfg(target_family = "wasm")]
            let iter = jobs.iter();
            let values = iter
                .map(|job| job.project(self.bank))
                .collect::<Result<Vec<_>>>()
                .ok()?;
            let _ = self.cached.set((seed, values));
        }
        let (key, values) = self.cached.get()?;
        if key != &seed {
            return None;
        }
        let n = self.plan.tokens.len();
        let mut router = columns(0, n * LAYERS, HIDDEN, EXPERTS);
        let mut experts = columns(1, n * LAYERS * CALLS, HIDDEN + INTER, OUTPUTS);
        let beta: [E4; TAU] = std::array::from_fn(|_| coins.draw_e4(b"qwen4/column"));
        for (job, Projected { v, r }) in jobs.iter().zip(values) {
            let l = job.layer;
            let buckets = &self.plan.buckets[l];
            let is_router = job.expert == ROUTER;
            let range = if is_router {
                0..n
            } else {
                buckets.range(job.expert)
            };
            // beta contracts all eighteen signed folds. Sharing R and V
            // only within this bucket gives R*(Y alpha) - V*(X alpha).
            let masks = alpha(&mut coins, range.len());
            for (i, a) in range.zip(masks) {
                let c = beta
                    .iter()
                    .zip(a)
                    .fold(E4::ZERO, |s, (&k, x)| s.add(k.scale(signed60(x.into()))))
                    .mul(job.scale);
                let (cols, row) = if is_router {
                    (&mut router, l * n + i)
                } else {
                    (&mut experts, l * n * CALLS + i)
                };
                let (x, y) = cols.split_at_mut(v.len());
                for (col, &k) in x.iter_mut().zip(v) {
                    col.weights[row] = E4::ZERO.sub(c.mul(k));
                }
                if is_router {
                    let order = circuit::order(&buckets.winners()[i]);
                    for (col, id) in y.iter_mut().zip(order) {
                        col.weights[row] = c.mul(r[id]);
                    }
                } else {
                    for (col, &k) in y.iter_mut().zip(r) {
                        col.weights[row] = c.mul(k);
                    }
                }
            }
        }
        let mut rhs = E4::ZERO;
        let down = &mut experts[HIDDEN + 3 * INTER..];
        for (l, b) in self.plan.buckets.iter().enumerate() {
            let mut by_token = vec![[0; CALLS]; n];
            for (i, call) in b.calls().iter().enumerate() {
                by_token[call.token as usize][call.rank as usize] = l * n * CALLS + i;
            }
            for (t, indices) in by_token.iter().enumerate() {
                let y = &self.plan.blocks[t * LAYERS + l].output;
                for (col, &value) in down.iter_mut().zip(y) {
                    let k = coins.draw_e4(b"qwen4/mixture");
                    rhs = rhs.add(k.scale(signed60(value.into())));
                    for (rank, &row) in indices.iter().enumerate() {
                        col.weights[row] = col.weights[row].add(k.scale(mix(rank) as u64));
                    }
                }
            }
        }
        router.extend(experts);
        Some((router, rhs))
    }
}

/// One layer's shared-down identity for the linked PM60 schedule.
/// Tables 1 and 2 are compact calls and i28 mixtures, in public bucket
/// and token order respectively. The application must bind that order,
/// the layer and statement, and supply its own activation and router
/// constraints. This projection alone only checks the linear mixture.
pub struct SharedDown<'a> {
    pub buckets: &'a Buckets,
    pub bank: &'a dyn Matrices,
    pub layer: usize,
}

impl Projection for SharedDown<'_> {
    fn columns(&self) -> usize {
        INTER + HIDDEN
    }

    fn wide_panels(&self) -> bool {
        self.buckets.calls().len() >= 1024
    }

    fn draw(&self, tr: &mut Transcript) -> Option<(Vec<SignedColumn>, E4)> {
        if self.layer >= LAYERS {
            return None;
        }
        let seed = tr.squeeze_digest(b"qwen4/shared-down/v1");
        let mut coins = Transcript::new(&seed, &model_digest());
        coins.absorb_u64(self.layer as u64);
        coins.absorb_bytes(b"route", self.buckets.winners().as_flattened());
        let r: Vec<_> = (0..HIDDEN).map(|_| coins.draw_e4(b"down/R")).collect();
        let masks = alpha(&mut coins, self.buckets.winners().len());
        // Compress the 18 token challenges with independent field coins.
        // Every occurrence of a token gets the same coefficient, even
        // when several occurrences are in the same physical panel.
        let lanes: [E4; TAU] = std::array::from_fn(|_| coins.draw_e4(b"down/lane"));
        let token: Vec<_> = masks
            .iter()
            .map(|row| {
                lanes.iter().zip(row).fold(E4::ZERO, |sum, (&k, &a)| {
                    sum.add(k.scale(signed60(a.into())))
                })
            })
            .collect();
        let mut ports: Vec<_> = (0..INTER)
            .map(|j| SignedColumn {
                table: 1,
                wire: X as usize + 8 * (HIDDEN + j),
                bits: 8,
                weights: vec![E4::ZERO; self.buckets.calls().len()],
            })
            .collect();
        for e in 0..=SHARED {
            let range = self.buckets.range(e);
            if range.is_empty() {
                continue;
            }
            let weights = matrix(self.bank, self.layer, e).ok()?;
            let v = transpose(&weights[2 * INTER * HIDDEN..], &r, INTER);
            for i in range {
                let call = self.buckets.calls()[i];
                let k = token[call.token as usize].scale(mix(call.rank as usize) as u64);
                for (port, &value) in ports.iter_mut().zip(&v) {
                    port.weights[i] = k.mul(value);
                }
            }
        }
        ports.extend(r.into_iter().enumerate().map(|(j, value)| SignedColumn {
            table: 2,
            wire: X as usize + 28 * j,
            bits: 28,
            weights: token.iter().map(|&k| E4::ZERO.sub(k.mul(value))).collect(),
        }));
        Some((ports, E4::ZERO))
    }
}

#[test]
#[ignore = "requires QWEN_GGUF pointing to the pinned model"]
fn shared_down_projected_opening() -> Result<()> {
    use crate::co_inference::dense::Panels;
    use spliff_core::{
        srel::{Port, WireLink},
        SrelBundle, TerminalProfile,
    };
    use spliff_verify::VerifierKey;
    let root = std::env::var_os("QWEN_GGUF").ok_or("missing QWEN_GGUF")?;
    let bank = IntegerBank::open(std::path::Path::new(&root))?;
    let input: Vec<_> = (0..2 * HIDDEN)
        .map(|i| (31 * i + i / HIDDEN) as i8)
        .collect();
    let traces = input
        .chunks_exact(HIDDEN)
        .map(|x| LayerTrace::execute(&bank, 0, x))
        .collect::<Result<Vec<_>>>()?;
    let scores: Vec<_> = traces
        .iter()
        .flat_map(|t| t.scores.iter().copied())
        .collect();
    let buckets = Buckets::route(&scores)?;
    let winners: Vec<_> = buckets
        .winners()
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect();
    let keys: Vec<_> = buckets.calls().iter().map(|c| c.key()).collect();
    let mut x = vec![];
    let mut y = vec![];
    for c in buckets.calls() {
        let t = &traces[c.token as usize];
        let e = &t.experts[c.rank as usize];
        x.extend_from_slice(&t.input);
        x.extend_from_slice(&e.hidden);
        y.extend_from_slice(&e.gate);
        y.extend_from_slice(&e.up);
    }
    let output: Vec<_> = traces
        .iter()
        .flat_map(|t| t.output.iter().copied())
        .collect();
    let routes = Panels::ranked(&winners, &input, &scores)?;
    let calls = Panels::new(&keys, &x, &y)?;
    let mixed = Panels::new(&winners, &[], &output)?;
    let mut links = buckets.links(&routes, &calls)?;
    for (t, &key) in winners.iter().enumerate() {
        links
            .bindings
            .push(WireLink::Pin(Port(2, t as u32, HEADER), 64, key));
        for (j, &value) in traces[t].output.iter().enumerate() {
            links.bindings.push(WireLink::Pin(
                Port(2, t as u32, X + 28 * j as u32),
                28,
                value as u64 & 0xfffffff,
            ));
        }
    }
    let vk = VerifierKey::from_srel(SrelBundle {
        name: "shared-down-test/v1".into(),
        tables: vec![routes.spec(), calls.spec(), mixed.spec()],
        hotwire: Some(links),
        shout_roms: vec![],
        twist_memories: vec![],
    });
    let profile = TerminalProfile::CompactZk;
    let projection = SharedDown {
        buckets: &buckets,
        bank: &bank,
        layer: 0,
    };
    let proof = spliff_prover::folded::prove_projected(
        &vk,
        &[],
        &[&routes, &calls, &mixed],
        profile,
        &projection,
    )
    .map_err(|e| format!("shared down proof: {e:?}"))?;
    let verify = |bytes: &[u8], claim: &SharedDown<'_>| {
        spliff_verify::folded::verify_projected(
            &vk,
            &[],
            bytes,
            profile,
            vec![2, 2 * CALLS, 2],
            claim,
        )
        .is_some()
    };
    assert!(verify(&proof, &projection));
    assert!(!verify(
        &proof,
        &SharedDown {
            layer: 1,
            ..projection
        }
    ));
    // No copy or pin touches h. Only the signed projection can reject
    // a change here when all keys and public mixtures stay the same.
    *x.last_mut().unwrap() ^= 1;
    let corrupt = Panels::new(&keys, &x, &y)?;
    buckets.links(&routes, &corrupt)?;
    if let Ok(bad) = spliff_prover::folded::prove_projected(
        &vk,
        &[],
        &[&routes, &corrupt, &mixed],
        profile,
        &projection,
    ) {
        assert!(!verify(&bad, &projection));
    }
    Ok(())
}
