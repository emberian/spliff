use super::*;
mod bandwidth;
pub(crate) mod digits;
mod standalone;
mod stage2;
use spliff_core::{srel::SparseRow, B4Ring, BitSliceOp::*, B4_P1, B4_P2};

#[test]
fn staged_inputs_match_compact_planes() {
    const HEIGHT: usize = 128;
    const N: usize = HEIGHT + 35;
    for ties in [0usize, 1, 4, 5, 32, 35, 63, 256] {
        let spec = TableSpec {
            name: "staging".into(),
            num_wires: ties as u32 + 7,
            num_hints: 5,
            public_ties: ties as u32,
            forward_schedule: vec![],
            onehot_chunks: vec![],
            constraints: vec![],
        };
        let stream = FixtureRows(&spec, N as u64);
        let pitch = ties.div_ceil(32);
        let mut public = vec![0; pitch * N];
        stream.fill_batch(0, N, &mut public, &mut vec![0; 5 * N.div_ceil(32)]);
        let mut statement = vec![0u8; (3 + ties * N).div_ceil(8)];
        for r in 0..N {
            for i in 0..ties {
                let bit = public[r * pitch + i / 32] >> (i % 32) & 1;
                let pos = 3 + r * ties + i;
                statement[pos / 8] |= (bit as u8) << (pos % 8);
            }
        }
        let stride = HEIGHT / 32;
        let words = stride * (ties + 5);
        let fill = |dst: &mut [u32], bytes: &[u8], compiled, parallel| {
            trace::Inputs {
                spec: &spec,
                stream: &stream,
                start: 0,
                rows: N,
                statement: Some((bytes, 3)),
            }
            .fill(dst, HEIGHT, compiled, parallel)
        };
        let mut dst = vec![0; words * 2];
        fill(&mut dst, &statement, false, true).unwrap();
        for (i, panel) in dst.chunks_exact(words).enumerate() {
            let start = i * HEIGHT;
            let n = HEIGHT.min(N - start);
            let reference = spliff_cpu::panel::inputs(&spec, &stream, start as u64, n);
            for (got, want) in panel
                .chunks_exact(stride)
                .zip(reference.chunks_exact(n.div_ceil(32)))
            {
                assert_eq!(&got[..want.len()], want);
                assert!(got[want.len()..].iter().all(|&x| x == 0));
            }
        }
        if ties == 256 {
            let mut direct = vec![0; words * 2];
            fill(&mut direct, &statement, true, false).unwrap();
            for (i, panel) in direct.chunks_exact(words).enumerate() {
                let src = &public[i * HEIGHT * pitch..];
                let n = src.len().min(HEIGHT * pitch);
                assert_eq!(&panel[..n], &src[..n]);
                assert!(panel[n..ties * stride].iter().all(|&x| x == 0));
                let expected = &dst[i * words + ties * stride..(i + 1) * words];
                assert_eq!(&panel[ties * stride..], expected);
            }
        }
        if ties != 0 {
            statement[0] ^= 1 << 3;
            dst.fill(0);
            assert!(matches!(
                fill(&mut dst, &statement, false, false),
                Err(spliff_prover::ProveError::InvalidRow)
            ));
        }
    }
}

#[test]
fn schedule_reuses_hint_destinations_and_checks_constraints() {
    let mut t = TableSpec {
        name: "reuse".into(),
        num_wires: 4,
        num_hints: 1,
        public_ties: 1,
        forward_schedule: vec![
            Hint { dst: 3, hint_idx: 0 },
            Not { dst: 3, a: 3 },
            Hint { dst: 3, hint_idx: 0 },
        ],
        onehot_chunks: vec![],
        constraints: vec![],
    };
    assert!(t.check_schedule());
    assert!(Program::new(&t).is_ok());
    t.constraints.push(SparseRow::affine_bit(vec![(4, 1)]));
    assert!(Program::new(&t).is_err());
    t.forward_schedule.push(Not { dst: 2, a: 3 });
    assert!(schedule(&t).is_err());
}

#[test]
#[ignore = "requires Vulkan 1.3 wave32 hardware"]
fn packed_panel() {
    let mut gpu = device::Gpu::open(0).expect("Vulkan device");
    let mut ops: Vec<_> = (0..260)
        .map(|hint_idx| Hint {
            dst: 2 + hint_idx,
            hint_idx,
        })
        .collect();
    ops.extend([
        And {
            dst: 262,
            a: 2,
            b: 3,
        },
        Xor {
            dst: 263,
            a: 2,
            b: 3,
        },
        Not { dst: 264, a: 262 },
        Maj3 {
            dst: 265,
            a: 3,
            b: 4,
            c: 5,
        },
        SkipAdd {
            dst_lo: 266,
            dst_hi: 267,
            inputs: [2, 3, 4, 5, 6, 7, 8],
        },
    ]);
    let mut constraints: Vec<_> = (0..67)
        .map(|i| SparseRow::product(vec![], 2, 201 + i))
        .collect();
    constraints.push(SparseRow::linear(vec![]));
    let t = TableSpec {
        name: "test".into(),
        num_wires: 268,
        public_ties: 0,
        num_hints: 260,
        forward_schedule: ops,
        onehot_chunks: vec![],
        constraints,
    };
    let mut seed = 7u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let key: Vec<_> = (0..2 * spliff_core::field::B4_RANK)
        .map(|_| B4Ring {
            p1: std::array::from_fn(|_| rand() % B4_P1),
            p2: std::array::from_fn(|_| rand() % B4_P2),
        })
        .collect();
    let pos: Vec<_> = (0..16 * 17).map(|_| rand()).collect();
    // Independent masks deliberately overlap, as in the replay XOF.
    let neg: Vec<_> = pos.iter().map(|_| rand()).collect();
    let mut plan = panel::Plan::new(Program::new(&t).unwrap(), 64, 1, &key, &pos, &neg).unwrap();
    let mut z = vec![0i32; 268];
    for (n, beta) in [(64, -2), (35, 3)] {
        if n == 35 {
            // Force the wide-table accumulation path on the two-ring KAT.
            plan.stripe = 1;
        }
        let hints: Vec<_> = (0..520).map(|_| rand()).collect();
        let alpha: Vec<_> = (0..n).map(|_| (rand() >> 24) as i8).collect();
        plan.inputs(&mut gpu, 1).copy_from_slice(&hints);
        let (ms, out) = plan
            .run(
                &mut gpu,
                &[(n as u32, beta)],
                n == 64,
                panel::Binding::Fixed(&alpha),
            )
            .unwrap();
        eprintln!("{n} columns trace, reduce, copy (ms) {ms:?}");
        let mut w = [[0i32; 268]; 64];
        for i in 0..n {
            let a = &mut w[i];
            a[1] = 1;
            for j in 0..260 {
                a[2 + j] = ((hints[2 * j + i / 32] >> (i % 32)) & 1) as i32;
            }
            a[262] = a[2] & a[3];
            a[263] = a[2] ^ a[3];
            a[264] = 1 - a[262];
            a[265] = i32::from(a[3] + a[4] + a[5] >= 2);
            let sum = a[2..9].iter().sum::<i32>();
            a[266] = (sum >> 1) & 1;
            a[267] = sum >> 2;
            for j in 0..268 {
                z[j] += a[j] * alpha[i] as i32 * beta;
            }
        }
        let (got, cm) = panel::unpack(out, 268);
        assert_eq!(got, z);
        let gram = &out[268 + spliff_core::b4::IMAGE..];
        for i in 0..64 {
            for j in 0..64 {
                let s = w[i].iter().zip(w[j]).map(|(a, b)| a * b).sum::<i32>()
                    + (201..268)
                        .map(|r| {
                            (w[i][r] & w[i][2]) * (w[j][r] & w[j][2])
                                + (w[i][r] ^ w[i][2]) * (w[j][r] ^ w[j][2])
                        })
                        .sum::<i32>();
                assert_eq!(gram[i * 64 + j] as i32, s, "Gram({i},{j})");
            }
            for j in 0..17 {
                let s = (0..268)
                    .map(|r| {
                        let ix = j * 16 + r / 32;
                        w[i][r]
                            * (((pos[ix] >> (r % 32)) & 1) as i32
                                - ((neg[ix] >> (r % 32)) & 1) as i32)
                    })
                    .sum::<i32>();
                assert_eq!(gram[4096 + j * 64 + i] as i32, s, "Bin1({j},{i})");
            }
        }
        for (q, prime) in [B4_P1, B4_P2].into_iter().enumerate() {
            let p = prime as i64;
            let psi = panel::ROOTS[q] as i64;
            let mut x = psi;
            for f in 0..256 {
                // Evaluate the folded polynomial directly, independently of the NTT.
                let eval: Vec<_> = z
                    .chunks(256)
                    .map(|c| {
                        c.iter()
                            .rev()
                            .fold(0i64, |v, &b| (v * x + i64::from(b)).rem_euclid(p))
                    })
                    .collect();
                let slot = |r: &B4Ring| if q == 0 { r.p1[f] } else { r.p2[f] };
                for h in 0..spliff_core::field::B4_RANK {
                    let expected = (0..2).fold(0, |s, r| {
                        (s + eval[r] * i64::from(slot(&key[spliff_core::field::B4_RANK * r + h])))
                            % p
                    });
                    assert_eq!(
                        slot(&cm[h]),
                        expected as u32,
                        "prime {q} rank {h} frequency {f}"
                    );
                }
                x = (x * psi % p) * psi % p;
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan 1.3 device"]
fn cpu_parity() {
    struct Stream;
    impl TableInputStream for Stream {
        fn total_rows(&self) -> u64 {
            8347
        }
        fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
            for i in 0..count {
                let v = (start as u32 + i as u32).wrapping_mul(0x49A27E9B);
                public[i] = v;
                for j in 0..15 {
                    hints[j * count.div_ceil(32) + i / 32] |= ((v >> (j + 4)) & 1) << (i % 32);
                }
            }
        }
    }
    let mut ops: Vec<_> = (0..15)
        .map(|hint_idx| Hint {
            dst: 5 + hint_idx,
            hint_idx,
        })
        .collect();
    ops.extend([
        Xor {
            dst: 20,
            a: 2,
            b: 5,
        },
        And {
            dst: 21,
            a: 20,
            b: 19,
        },
    ]);
    let spec = TableSpec {
        name: "public".into(),
        num_wires: 22,
        num_hints: 15,
        public_ties: 3,
        onehot_chunks: vec![],
        forward_schedule: ops,
        constraints: vec![SparseRow::product(vec![(21, 1)], 20, 19)],
    };
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let mut multi = spliff_cpu::composite::CompositeEngine::new(0);
    multi.add(
        VulkanRdnaEngine::try_new().unwrap(),
        std::time::Duration::from_millis(3),
    );
    let mut linear = spec.clone();
    linear.constraints.clear();
    for (spec, mode) in [
        (spec, PrivacyMode::ZkStructuralZeroSkip),
        (linear, PrivacyMode::ZkConstantTime),
    ] {
        let reference =
            spliff_cpu::CpuEngine::scalar().prove_table_fused(5, &spec, &Stream, &[7; 32], mode);
        let got = gpu.prove_table_fused(5, &spec, &Stream, &[7; 32], mode);
        let ranged = multi.prove_table_fused(5, &spec, &Stream, &[7; 32], mode);
        assert_eq!(ranged.folded_z, reference.folded_z);
        assert_eq!(ranged.folded_b4_cm, reference.folded_b4_cm);
        assert_eq!(
            ranged.panel_commitments_digest,
            reference.panel_commitments_digest
        );
        assert_eq!(got.folded_z, reference.folded_z);
        assert_eq!(got.folded_b4_cm, reference.folded_b4_cm);
        assert_eq!(
            got.panel_commitments_digest,
            reference.panel_commitments_digest
        );
        got.telemetry.assert_no_reread_regression();
    }
}

#[test]
#[ignore = "requires a Vulkan 1.3 device"]
fn verified_receipt() {
    use spliff_core::{SrelBundle, PROOF_MAGIC};
    use spliff_verify::VerifierKey;
    struct Input;
    impl TableInputStream for Input {
        fn total_rows(&self) -> u64 {
            32
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], dst: &mut [u32]) {
            for (word, source) in dst.iter_mut().zip([0x12345678u32, 0x76543210]) {
                *word = (source >> start) & (u32::MAX >> (32 - n));
            }
        }
    }
    let t = TableSpec {
        name: "and".into(),
        num_wires: 5,
        num_hints: 2,
        public_ties: 0,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
        forward_schedule: vec![
            Hint {
                dst: 2,
                hint_idx: 0,
            },
            Hint {
                dst: 3,
                hint_idx: 1,
            },
            And { dst: 4, a: 2, b: 3 },
        ],
    };
    let b = SrelBundle {
        name: "and".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let device = VulkanRdnaEngine::try_new().unwrap();
    let statement = b"and-panel";
    let mut proof = spliff_prover::try_prove_relation(
        &device,
        &b,
        statement,
        &[&Input],
        PrivacyMode::ZkConstantTime,
    )
    .unwrap();
    assert!(proof.starts_with(PROOF_MAGIC) && proof.len() < 40000);
    let vk = VerifierKey::from_srel(b);
    let now = Instant::now();
    assert!(vk.verify(statement, &proof));
    eprintln!(
        "{} 32 AND rows, {} bytes, verify {:.3} ms",
        device.device_name(),
        proof.len(),
        now.elapsed().as_secs_f64() * 1000.
    );
    assert!(!vk.verify(b"other", &proof));
    assert!(!vk.verify(statement, &proof[..proof.len() - 1]));
    *proof.last_mut().unwrap() ^= 1;
    assert!(!vk.verify(statement, &proof));
}

#[test]
#[ignore = "requires Vulkan 1.3 and emitted srel bundles"]
fn emitted_schedules() {
    struct Single(&'static str);
    impl TableInputStream for Single {
        fn total_rows(&self) -> u64 {
            1
        }
        fn fill_batch(&self, _: u64, _: usize, public: &mut [u32], hints: &mut [u32]) {
            if self.0 == "simon128" {
                // The compact schedule uses the public output in affine
                // rows. Supply the emitted relation's known-answer pair.
                let input = [0x6373656420737265u64, 0x6c6c657661727420];
                public.copy_from_slice(&[0x1e54fe3f, 0x49681b1e, 0xf84e0bbc, 0x65aa832a]);
                for (i, bit) in hints.iter_mut().enumerate() {
                    *bit = (input[i / 64] >> (i % 64)) as u32 & 1;
                }
                return;
            }
            if self.0 == "keccak" {
                // keccakProgram: round 0 on the zero state has iota=1.
                // Its cycle pointer has radix-4, radix-4 and radix-2 digits.
                assert_eq!(hints.len(), 1634);
                public.fill(0);
                hints.fill(0);
                for i in [1600, 1624, 1628, 1632] {
                    hints[i] = 1;
                }
                return;
            }
            for (i, word) in public.iter_mut().enumerate() {
                *word = (i as u32 + 1).wrapping_mul(0x9e3779b9);
            }
            for (i, word) in hints.iter_mut().enumerate() {
                *word = ((i as u32 + 1).wrapping_mul(0x9e3779b9)) >> 31;
            }
        }
    }
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::scalar();
    for name in ["sha256", "blake3", "simon128", "keccak"] {
        let b = fixture(name);
        let spec = &b.tables[0];
        let run = |e: &dyn FusedTableEngine| {
            e.prove_table_fused(
                0,
                spec,
                &Single(name),
                &b.vk_digest(),
                PrivacyMode::ZkConstantTime,
            )
        };
        let expected = run(&cpu);
        let got = run(&gpu);
        assert_eq!(
            got.panel_commitments_digest, expected.panel_commitments_digest,
            "{name} transcript"
        );
        assert!(
            got.folded_z == expected.folded_z && got.folded_b4_cm == expected.folded_b4_cm,
            "{name} fold"
        );
    }
}

#[test]
#[ignore = "requires Vulkan 1.3 wave32 hardware"]
fn shared_columns_and_affine_gather() {
    struct Rows;
    impl TableInputStream for Rows {
        fn total_rows(&self) -> u64 {
            8193
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                let x = (start as usize + i) % 256;
                h[x * n.div_ceil(32) + i / 32] |= 1 << (i % 32);
            }
        }
    }
    let t = TableSpec {
        name: "pointer".into(),
        num_wires: 259,
        public_ties: 0,
        num_hints: 256,
        constraints: vec![SparseRow::affine_bit(vec![(1, 1), (3, -1)])],
        onehot_chunks: vec![spliff_core::OneHotChunkSpec {
            base_wire: 3,
            log_width: 8,
        }],
        forward_schedule: (0..256)
            .map(|i| Hint {
                dst: 3 + i,
                hint_idx: i,
            })
            .collect(),
    };
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::scalar();
    let mode = PrivacyMode::ZkConstantTime;
    let run = |e: &dyn FusedTableEngine| e.prove_table_fused(0, &t, &Rows, &[42; 32], mode);
    let trace = |e: &dyn FusedTableEngine| {
        let mut bits = Vec::new();
        let mut sizes = Vec::new();
        e.trace_table(&t, &Rows, mode, &mut |n, _, words| {
            sizes.push(n);
            bits.extend_from_slice(words);
            Ok(())
        })
        .unwrap();
        assert_eq!(sizes, [8192, 1]);
        bits
    };
    assert!(trace(&cpu) == trace(&gpu));
    let a = run(&cpu);
    let b = run(&gpu);
    assert_eq!(a.panel_commitments_digest, b.panel_commitments_digest);
    assert_eq!(a.folded_z, b.folded_z);
    assert_eq!(a.folded_b4_cm, b.folded_b4_cm);
    let cols: Vec<Vec<u8>> = (0..37)
        .map(|i| {
            let mut v = vec![0; 259];
            v[1] = 1;
            v[3 + i * 7] = 1;
            v
        })
        .collect();
    let image = |e: &dyn FusedTableEngine| e.commit_binary(&cols, &t.onehot_chunks, mode).unwrap();
    assert!(image(&cpu) == image(&gpu));
    // Both bits lie within the same logical selector, on different rings.
    let mut malformed = cols;
    malformed[0][258] = 1;
    assert!(gpu
        .commit_binary(&malformed, &t.onehot_chunks, mode)
        .is_err());
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn replay_checks_whole_selectors_and_padding() {
    struct Row(u32);
    impl TableInputStream for Row {
        fn total_rows(&self) -> u64 {
            1
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], hints: &mut [u32]) {
            hints[0] = self.0 & 1;
            hints[1] = self.0 >> 1;
        }
    }
    let t = TableSpec {
        name: "wide-selector".into(),
        num_wires: 16386,
        public_ties: 0,
        num_hints: 2,
        onehot_chunks: vec![spliff_core::OneHotChunkSpec { base_wire: 2, log_width: 14 }],
        constraints: vec![],
        forward_schedule: vec![
            Hint { dst: 2, hint_idx: 0 },
            Hint { dst: 16385, hint_idx: 1 },
        ],
    };
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    for bits in 0u32..4 {
        let result = gpu.try_prove_table(0, &t, &Row(bits), &[9; 32], PrivacyMode::ZkConstantTime);
        assert_eq!(result.is_ok(), bits.count_ones() == 1);
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn packed_hint_steps_match_cpu() {
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    for pack in [2, 4, 8, 16] {
        let t = TableSpec {
            name: "packed-hints".into(),
            num_wires: 65536 / pack,
            public_ties: 0,
            num_hints: 3,
            onehot_chunks: vec![],
            constraints: vec![],
            forward_schedule: (0..3).map(|i| Hint { dst: 2 + i, hint_idx: i }).collect(),
        };
        let stream = FixtureRows(&t, u64::from(37 * pack + 1));
        let trace = |engine: &dyn FusedTableEngine| {
            let mut out = Vec::new();
            engine.trace_table(&t, &stream, PrivacyMode::ZkConstantTime, &mut |_, p, words| {
                assert_eq!(p, pack as usize);
                out.extend_from_slice(words);
                Ok(())
            }).unwrap();
            out
        };
        assert!(trace(&gpu) == trace(&spliff_cpu::CpuEngine::scalar()));
    }
}

fn fixture(name: &str) -> spliff_core::SrelBundle {
    let path = std::env::var_os("SPLIFF_SREL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../srel"))
        .join(format!("{name}.srel"));
    spliff_core::SrelBundle::decode(&std::fs::read(path).unwrap()).unwrap()
}

// Deliberately supply unrelated public outputs. A fast path which recomputes
// the claimed digest instead of copying it must disagree with the interpreter.
struct FixtureRows<'a>(&'a TableSpec, u64);
impl TableInputStream for FixtureRows<'_> {
    fn total_rows(&self) -> u64 {
        self.1
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], h: &mut [u32]) {
        let stride = n.div_ceil(32);
        let words = self.0.public_ties.div_ceil(32) as usize;
        // Computed wires can precede the selector wires in an RV table.
        // Resolve each selector through its actual hint instruction.
        let mut hints = Vec::new();
        if !self.0.onehot_chunks.is_empty() {
            hints.resize(self.0.num_wires as usize, None);
            for op in &self.0.forward_schedule {
                if let Hint { dst, hint_idx } = *op {
                    hints[dst as usize] = Some(hint_idx as usize);
                }
            }
        }
        for i in 0..n {
            let r = start as u32 + i as u32;
            let value = |j: u32| {
                let x = r.wrapping_mul(0x7f4a7c15) ^ j.wrapping_mul(0x9e3779b9);
                (x ^ (x >> 13)).wrapping_mul(0x85ebca6b)
            };
            for j in 0..words {
                public[i * words + j] = value(j as u32 + 27);
            }
            for j in 0..self.0.num_hints as usize {
                h[j * stride + i / 32] |= ((value(j as u32 / 32) >> (j % 32)) & 1) << (i % 32);
            }
            for c in &self.0.onehot_chunks {
                let len = 1u32 << c.log_width;
                for b in 0..len {
                    let j = hints[(c.base_wire + b) as usize].expect("selector hint");
                    let x = &mut h[j * stride + i / 32];
                    *x = (*x & !(1 << (i % 32)))
                        | (u32::from(b == value(c.base_wire) % len) << (i % 32));
                }
            }
        }
    }
}

fn check_fixture(gpu: &VulkanRdnaEngine, t: &TableSpec, rows: u64) {
    let cpu = spliff_cpu::CpuEngine::scalar();
    let input = FixtureRows(t, rows);
    let mode = PrivacyMode::ZkConstantTime;
    let trace = |e: &dyn FusedTableEngine| {
        let mut w = vec![];
        e.trace_table(t, &input, mode, &mut |_, _, x| {
            w.extend_from_slice(x);
            Ok(())
        })
        .unwrap();
        w
    };
    let a = trace(&cpu);
    let b = trace(gpu);
    assert_eq!(a.len(), b.len());
    if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
        panic!(
            "{} packed word {i}: CPU {:08x} GPU {:08x}",
            t.name, a[i], b[i]
        );
    }
    let run = |e: &dyn FusedTableEngine| e.prove_table_fused(0, t, &input, &[23; 32], mode);
    let expected = run(&cpu);
    let got = run(gpu);
    eprintln!(
        "{} {} rows={rows} ops={} trace_ms={:.3} stage1_ms={:.3}",
        gpu.device_name(),
        t.name,
        t.forward_schedule.len(),
        got.telemetry.trace_ms,
        got.telemetry.stage1_fused_ms
    );
    assert!(expected.folded_z == got.folded_z, "{} Z", t.name);
    assert!(expected.folded_b4_cm == got.folded_b4_cm, "{} B4", t.name);
    assert_eq!(
        expected.panel_commitments_digest, got.panel_commitments_digest,
        "{} transcript",
        t.name
    );
}

#[test]
#[ignore = "requires Vulkan and emitted descriptors"]
fn weighted_and_rv_parity() {
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    for name in ["sha256", "blake3", "rv64im"] {
        for t in &fixture(name).tables {
            let (pack, k) = spliff_core::b4::layout(t.num_wires as usize).unwrap();
            let rows = if name == "rv64im" { 71 } else { pack * k + 37 };
            check_fixture(&gpu, t, rows as u64);
        }
    }
}

#[cfg(feature = "spliff-apps")]
#[test]
fn compiled_pinned_hashes() {
    use spliff_apps::hashes::{batch, Hash};
    for (hash, kernel) in [
        (Hash::Sha256, device::TRACE_SHA256),
        (Hash::Blake3, device::TRACE_BLAKE3),
        (Hash::Keccak, device::TRACE_KECCAK),
    ] {
        let mut b = batch(hash, 1, false).unwrap().srel;
        let t = &mut b.tables[0];
        // SPLIFF_SREL_DIR can explicitly select a linked round schedule.
        assert_eq!(trace::compiled(t), b.hotwire.is_none().then_some(kernel));
        t.forward_schedule.pop();
        assert!(trace::compiled(t).is_none());
    }
}

#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "requires Vulkan hardware"]
fn compact_keccak_partial_panel() {
    use spliff_apps::hashes::{batch, Hash};
    let w = batch(Hash::Keccak, 165, false).unwrap();
    let t = &w.srel.tables[0];
    let full = w.srel.hotwire.is_none();
    assert_eq!(trace::compiled(t), full.then_some(device::TRACE_KECCAK));
    let input = w.streams()[0];
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::scalar();
    let trace = |e: &dyn FusedTableEngine, mode| {
        let mut out = Vec::new();
        e.trace_table(t, input, mode, &mut |_, _, words| {
            out.extend_from_slice(words);
            Ok(())
        })
        .unwrap();
        out
    };
    let expected = trace(&cpu, PrivacyMode::ZkConstantTime);
    for mode in [PrivacyMode::default(), PrivacyMode::ZkConstantTime] {
        let actual = trace(&gpu, mode);
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
    }
}

#[test]
fn compiled_requires_exact_descriptor() {
    for (name, kernel) in [
        ("sha256", device::TRACE_SHA256),
        ("blake3", device::TRACE_BLAKE3),
    ] {
        let mut t = fixture(name).tables.remove(0);
        assert_eq!(trace::compiled(&t), Some(kernel));
        t.constraints.swap(0, 1);
        assert_eq!(trace::compiled(&t), None);
        t.constraints.swap(0, 1);
        t.forward_schedule.pop();
        assert_eq!(trace::compiled(&t), None);
    }
}

#[test]
#[ignore = "requires Vulkan and emitted descriptors"]
fn windowed_scratch_parity() {
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    // Disturb only the name so the weighted schedules, including scratch
    // overwrites across window boundaries, run on the generic evaluator.
    for name in ["sha256", "blake3"] {
        let mut t = fixture(name).tables.remove(0);
        t.name.push_str("-generic");
        assert_eq!(trace::compiled(&t), None);
        check_fixture(&gpu, &t, 37);
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn adapter_selection() {
    let devices = VulkanRdnaEngine::available_devices().unwrap();
    assert!(!devices.is_empty());
    assert!(VulkanRdnaEngine::with_device_index(devices.len()).is_err());
    assert_eq!(
        VulkanRdnaEngine::try_new().unwrap().device_name(),
        devices[0].name
    );
    let mut multi = spliff_cpu::composite::CompositeEngine::new(0);
    let spec = fixture("rv64im").tables.remove(0);
    for (i, d) in devices.iter().enumerate() {
        eprintln!("Vulkan {} {} discrete={}", d.index, d.name, d.discrete);
        assert_eq!(i, d.index);
        assert!(!d.name.to_lowercase().contains("llvmpipe"));
        assert!(!devices[..i]
            .iter()
            .any(|prev| prev.uuid == d.uuid || (!prev.discrete && d.discrete)));
        let gpu = VulkanRdnaEngine::with_device_index(i).unwrap();
        assert_eq!(gpu.device_name(), d.name);
        check_fixture(&gpu, &spec, 39);
        multi.add(gpu, std::time::Duration::from_millis(3));
    }
    // Exercise sharing across multiple Vulkan GPUs, including a short final tile.
    let columns: Vec<Vec<u8>> = (0..37)
        .map(|i| {
            (0..spec.num_wires)
                .map(|j| u8::from((j + i) % 7 == 0))
                .collect()
        })
        .collect();
    let cm = |e: &dyn FusedTableEngine| {
        e.commit_binary(&columns, &[], PrivacyMode::ZkConstantTime)
            .unwrap()
    };
    assert!(cm(&multi) == cm(&spliff_cpu::CpuEngine::scalar()));
}

#[test]
#[ignore = "full 64K SHA-256 Stage 1 on Vulkan and native CPU"]
fn sha256_64k() {
    let t = fixture("sha256").tables.remove(0);
    let rows = FixtureRows(&t, 65536);
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let run = |e: &dyn FusedTableEngine| {
        let state = e.prove_table_fused(0, &t, &rows, &[23; 32], PrivacyMode::ZkConstantTime);
        eprintln!(
            "{} 65536 rows, {} panels, trace {:.3} ms, Stage 1 {:.3} ms",
            e.name(),
            state.num_panels,
            state.telemetry.trace_ms,
            state.telemetry.stage1_fused_ms
        );
        state
    };
    let got = run(&gpu);
    let expected = run(&spliff_cpu::CpuEngine::new());
    assert!(expected.folded_z == got.folded_z);
    assert!(expected.folded_b4_cm == got.folded_b4_cm);
    assert_eq!(
        expected.panel_commitments_digest,
        got.panel_commitments_digest
    );
}
