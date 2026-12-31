use super::*;
use fixed::{Lut::*, *};

#[test]
fn bracket_rounding_and_luts() {
    for x in [
        vec![0; 2048],
        vec![i32::MAX, i32::MIN],
        vec![1, -10, 65536, -SCALE],
    ] {
        for l2 in [false, true] {
            let n = if l2 { 1 } else { x.len() as u128 };
            let d = n * EPS
                + x.iter()
                    .map(|&v| (i128::from(v) * i128::from(v)) as u128)
                    .sum::<u128>();
            let s = u128::from(inverse(&x, l2));
            assert!(s * s * d <= n << 96 && (s + 1) * (s + 1) * d > n << 96);
        }
    }
    assert_eq!(rescale(-3, 1), -2);
    assert_eq!(rescale(3, 1), 2);
    assert_eq!(mul(-1, SCALE / 2), -1);
    assert_eq!(dot(&[1, 1], &[SCALE / 2, SCALE / 2]), 1);
    assert_eq!(dot(&[i32::MAX; 8192], &[i32::MAX; 8192]), i32::MAX);
    assert_eq!(softmax(&[7, 7]), [SCALE / 2, SCALE / 2]);
    assert_eq!(lut(Exp, 0), SCALE);
    assert_eq!(lut(Sigmoid, 0), SCALE / 2);
    assert_eq!(lut(Softplus, 0), 726817);
    assert_eq!(lut(Silu, i32::MIN), 0);
    assert_eq!(lut(Silu, i32::MAX), i32::MAX);
    for i in 0..1024 {
        let x = i * 16384 + 8129;
        assert_eq!(lut(Sigmoid, x) + lut(Sigmoid, -x), SCALE);
        for k in [Silu, Softplus] {
            assert_eq!(lut(k, x) - lut(k, -x), x);
        }
    }
    for p in [0, 1, 17, CONTEXT - 1] {
        for (j, (c, s)) in rope(p).into_iter().enumerate() {
            let phase = p as f64 * 1e7f64.powf(-(j as f64) / 32.);
            assert!((f64::from(c) - phase.cos() * f64::from(SCALE)).abs() < 1.);
            assert!((f64::from(s) - phase.sin() * f64::from(SCALE)).abs() < 1.);
        }
    }
}

#[test]
fn ties_and_sampling() -> Result<()> {
    let logits = vec![i32::MIN, 2, 2, 2];
    assert_eq!(CpuBackend.argmax(&logits)?, 1);
    assert_eq!(top(&logits, 2), [1, 2]);
    let t = LmHeadTrace {
        mixer: HcTrace {
            norm: vec![],
            mixed: vec![],
            output: vec![],
            inject: vec![],
        },
        linear: vec![],
        logits,
        next_token_id: 1,
    };
    assert_eq!(t.sample_top_k(1, u64::MAX)?, 1);
    assert_eq!(t.sample_top_k(2, 0)?, 1);
    assert_eq!(t.sample_top_k(2, 1 << 63)?, 2);
    assert!(t.sample_top_k(5, 0).is_err());
    assert!(validate(&[], 1).is_err());
    assert!(validate(&[VOCAB as u32], 1).is_err());
    assert!(validate(&[0], usize::MAX).is_err());
    Ok(())
}

#[test]
fn pinned_catalog_and_hash_boundaries() -> Result<()> {
    let cat = FullQwen4Catalog::pinned()?;
    assert_eq!(cat.tensors().len(), 912);
    assert_eq!(
        cat.tensors()
            .filter(|t| t.name.starts_with("blk.40."))
            .count(),
        30
    );
    let ple = cat.ple();
    let a = ple.rows(&[1, 2, 3]);
    assert_eq!(&a[..8], &ple.rows(&[2, 3])[..8]);
    assert_ne!(&a[8..], &ple.rows(&[2, 3])[8..]);
    assert_eq!(ple.rows(&[9419, ple.eos, 3]), ple.rows(&[3]));
    let name = "per_layer_token_embd.weight";
    let t = cat.tensor(name)?;
    assert_eq!(t.shard, 1);
    assert_eq!(t.dims, [128, 160003584]);
    assert_eq!(cat.pages(name, 8191, 2)?, 0..2);
    assert!(cat.pages(name, usize::MAX, 2).is_err());
    assert!(cat.opening(name, t.page_count()).is_err());
    let mut bytes = cat.to_bytes();
    assert!(FullQwen4Catalog::from_bytes(&bytes[..bytes.len() - 1], MODEL_ROOT).is_err());
    for offset in [8, bytes.len() - 1] {
        bytes[offset] ^= 1;
        assert!(FullQwen4Catalog::from_bytes(&bytes, MODEL_ROOT).is_err());
        bytes[offset] ^= 1;
    }
    Ok(())
}

#[test]
fn sparse_budget_and_tail() -> Result<()> {
    let model = FullQwen4IntModel {
        catalog: FullQwen4Catalog::pinned()?,
        paths: Default::default(),
        dense: false,
        cache: Mutex::default(),
        accessed: Mutex::default(),
    };
    let mut cpu = CpuBackend;
    let g = Int {
        model: &model,
        backend: RefCell::new(&mut cpu),
        linear: RefCell::default(),
    };
    let q = vec![SCALE; 512];
    let mut blocks = vec![vec![0; 128]; 513];
    assert_eq!(graph::select(&g, &q, &blocks[..512], 2051).len(), 2051);
    assert_eq!(
        graph::select(&g, &q, &blocks, 2052),
        (0..2048).collect::<Vec<_>>()
    );
    blocks[512][0] = SCALE;
    let chosen = graph::select(&g, &q, &blocks, 2055);
    assert_eq!(chosen.len(), 2051);
    assert_eq!(&chosen[2044..], &[2048, 2049, 2050, 2051, 2052, 2053, 2054]);
    Ok(())
}

#[test]
#[ignore = "set QWEN4_MODEL to the directory containing UD-Q4_K_M"]
fn projection_authenticates_partial_pages() -> Result<()> {
    use spliff_core::{
        field::{signed60, P60},
        E4,
    };

    let model = FullQwen4IntModel::open(Path::new(&std::env::var("QWEN4_MODEL")?))?;
    let name = "output.weight";
    let t = model.catalog.tensor(name)?;
    let first = t.page_rows() - 129;
    let r: Vec<_> = (0..267u64)
        .map(|i| E4([i, P60 - 1 - i, 1 << 30, i * 0x123456789abc]))
        .collect();
    let mut calls = vec![];
    let (v, shifts) = model.catalog.project_from(name, first, &r, |s, p| {
        calls.push(p);
        model.load(s, p)
    })?;
    assert_eq!(calls, [0, 1]);
    let (matrix, reference) = model.matrix(name, first, r.len())?;
    assert_eq!(shifts, reference);
    assert_eq!(v.len(), t.dims[0]);
    for (j, value) in v.into_iter().enumerate() {
        let expected = E4(std::array::from_fn(|l| {
            signed60(
                matrix
                    .chunks_exact(t.dims[0])
                    .zip(&r)
                    .map(|(row, k)| i128::from(row[j]) * i128::from(k.0[l]))
                    .sum(),
            )
        }));
        assert_eq!(value, expected);
    }
    // Tampering outside the selected rows must also fail authentication.
    for bad in 0..2 {
        assert!(model
            .catalog
            .project_from(name, first, &r, |s, p| {
                let mut page = model.load(s, p)?;
                if p == bad {
                    let offset = if p == 0 { 0 } else { page.len() - 1 };
                    page[offset] ^= 1;
                }
                Ok(page)
            })
            .is_err());
    }
    Ok(())
}

#[test]
#[ignore = "set QWEN4_MODEL to the directory containing UD-Q4_K_M"]
fn shards_replay_openings_and_draft() -> Result<()> {
    let m = FullQwen4IntModel::open(Path::new(&std::env::var("QWEN4_MODEL")?))?;
    let mut formats = BTreeSet::new();
    for t in m.catalog.tensors() {
        let name = t.name.as_str();
        let p = t.page_count() - 1;
        let mut proof = m.catalog.opening(name, p)?;
        let mut bytes = m.page(name, p)?;
        proof.verify(MODEL_ROOT, name, p, &bytes)?;
        if !formats.insert(t.ggml_type) {
            continue;
        }
        let n = bytes.len() / t.row_bytes();
        let first = p * t.page_rows();
        assert_eq!(
            proof.values(MODEL_ROOT, name, p, &bytes)?,
            m.read(name, first, n)?
        );
        assert_eq!(
            proof.matrix(MODEL_ROOT, name, p, &bytes)?,
            m.matrix(name, first, n)?
        );
        assert!(proof.verify(MODEL_ROOT, "other", p, &bytes).is_err());
        assert!(proof.verify(MODEL_ROOT, name, p + 1, &bytes).is_err());
        bytes[0] ^= 128;
        assert!(proof.verify(MODEL_ROOT, name, p, &bytes).is_err());
        bytes[0] ^= 128;
        proof.info.offset ^= 32;
        assert!(proof.verify(MODEL_ROOT, name, p, &bytes).is_err());
        proof.info.offset ^= 32;
        proof.ple.multipliers[0] ^= 1;
        assert!(proof.verify(MODEL_ROOT, name, p, &bytes).is_err());
        proof.ple.multipliers[0] ^= 1;
        proof.tensor_path[0][0] ^= 1;
        assert!(proof.verify(MODEL_ROOT, name, p, &bytes).is_err());
    }
    assert_eq!(formats.len(), 9);
    m.record_pages();
    let trace = m.forward(&[9419, 1814])?;
    let seen = || {
        m.accessed_pages()
            .into_iter()
            .map(|(s, _)| s)
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(seen().len(), 882);
    let t = &trace.tokens[1];
    assert_eq!(t.layers.len(), 40);
    assert_eq!(t.layers.iter().filter(|l| l.gdn.is_some()).count(), 30);
    assert_eq!(t.head.logits.len(), VOCAB);
    assert_eq!(top(&t.head.logits, 5), [0, 11, 13, 198, 271]);
    assert_eq!(t.head.next_token_id, 0);
    assert_eq!(m.predict(&[9419, 1814])?, t.head.next_token_id);
    assert_eq!(t.head.logits[0], 17887973);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    assert!(pool.install(|| m.forward(&[9419, 1814]))? == trace);
    let draft = m.draft(&trace, t.head.next_token_id)?;
    assert_eq!(draft.layer.layer, 40);
    assert_eq!(draft.head.logits.len(), VOCAB);
    assert_eq!(
        seen(),
        m.catalog.tensors().map(|t| t.name.clone()).collect()
    );
    Ok(())
}
