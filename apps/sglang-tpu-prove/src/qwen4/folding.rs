//! Recompute separate blinded block images while folding both input streams.
//! Sparse challenges are drawn in stream order, independently of I/O batching.
use super::{bitness, blocks, trace_parts, validate, Part, H};
use crate::{
    backend,
    field::{mul, red},
    metal, millis,
    ntt::{fold, Challenge, Key, BLIND, C, D},
    transcript::{Coins, Tape},
    Result,
};
use qwen4_wasm_verify::{
    descriptor::{
        header, BLOCKS_PER_COLUMN, BLOCK_BITS, BLOCK_BYTES, KEY_LABEL, ROOT_LABEL, TRACE_LABEL,
    },
    parse_request, prepare_verifier,
};
use std::{fs, path::Path, time::Instant};

struct Fold {
    image: Vec<u64>,
    blind: Vec<i64>,
    data: Vec<i64>,
    rng: Coins,
    count: usize,
    gpu: bool,
    evaluations: Option<crate::qwen4_full::evaluations::Evaluations>,
}

impl Fold {
    fn new(rng: Coins, gpu: bool) -> Result<Self> {
        if gpu {
            backend::column_init(BLOCK_BITS)?;
        }
        Ok(Self {
            image: vec![0; C],
            blind: vec![0; BLIND],
            data: vec![0; BLOCK_BITS],
            rng,
            count: 0,
            gpu,
            evaluations: None,
        })
    }

    fn batch(&mut self, bits: &[u8], blinds: &[Vec<i64>], images: &[Vec<u64>]) -> Result<()> {
        let n = blinds.len();
        if n == 0 || bits.len() != n * BLOCK_BYTES || images.len() != n {
            return Err("wrong fold geometry".into());
        }
        let coins = Challenge::batch(&mut self.rng, n);
        if let Some(e) = &mut self.evaluations {
            e.batch(bits, &coins)?;
        }
        for (image, coin) in images.iter().zip(&coins) {
            for (j, (a, &x)) in self.image.iter_mut().zip(image).enumerate() {
                *a = red(*a + mul(coin.freq[j % D], x));
            }
        }
        if self.gpu {
            backend::column_batch(bits, &coins)?;
        } else {
            let partial = metal::fold_bits(&blocks::words(bits), BLOCK_BITS, &coins, None);
            for (x, y) in self.data.iter_mut().zip(partial) {
                *x += y;
            }
        }
        for (x, y) in self.blind.iter_mut().zip(fold(blinds, &coins, false)) {
            *x += y;
        }
        self.count += n;
        Ok(())
    }

    fn finish(mut self, blocks: usize) -> Result<Vec<i64>> {
        if self.count != blocks {
            return Err("incomplete block fold".into());
        }
        if self.gpu {
            self.data = backend::column_end(BLOCK_BITS, 48 * blocks as i64)?;
        }
        if let Some(e) = self.evaluations {
            e.finish(&self.data)?;
        }
        self.data.append(&mut self.blind);
        let key = Key::new(KEY_LABEL, BLOCK_BITS + BLIND);
        if key.commit(&self.data) != self.image {
            return Err("folded opening mismatch".into());
        }
        Ok(self.data)
    }
}

fn checked_root(key: &Path, file: &str, prefix: &[u8]) -> Result<Vec<u8>> {
    let root = fs::read(key.join(file))?;
    if !root.starts_with(prefix) || root.len() != prefix.len() + C * 8 {
        return Err("invalid opening header".into());
    }
    Ok(root)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Audit {
    Fold,
    Joint,
    Bridge,
}

pub fn audit(src: &Path, key: &Path, trace: &Path, request: &Path, mode: Audit) -> Result<()> {
    let joint = mode != Audit::Fold;
    let bridge = mode == Audit::Bridge;
    let start = Instant::now();
    let parts = validate(src)?;
    let weights = checked_root(key, "qwen4_35b.model", &header(&parts))?;
    let (online, prefix) = trace_parts(trace)?;
    let trace_key = trace.join("key");
    let mut activations = checked_root(&trace_key, "trace.root", &prefix)?;
    let request = fs::read(request)?;
    let g = prepare_verifier(&weights).ok_or("invalid model")?.geometry;
    let ids = parse_request(&request).ok_or("invalid request")?;
    super::choices::check_trace(trace, &g.trace, &ids)?;
    crate::qwen4_full::replay::scores(src, trace, &g.trace)?;
    let mut tr = Tape::new(None, &weights, &request);
    tr.seed(if bridge {
        "qwen4/text/private bitness evaluation fold/v1"
    } else if joint {
        "qwen4/text/private joint reduction/v2"
    } else {
        "qwen4/text/private block fold/v2"
    });
    tr.raw(&mut activations)?;
    let streams: [(&Path, &[Part]); 2] = [(src, &parts), (trace, &online)];
    let (mut replay, report) = if joint {
        let (check, info) = bitness::check(&mut tr, &streams)?;
        (Some(check), info)
    } else {
        (None, "null".to_owned())
    };
    let evaluations = if bridge {
        let check = replay.as_ref().ok_or("missing bitness endpoints")?;
        Some(crate::qwen4_full::evaluations::Evaluations::commit(
            &mut tr,
            &streams,
            H / 8,
            &check.sr,
            &check.point,
            check.remaining,
        )?)
    } else {
        None
    };
    let mut fold = Fold::new(tr.coins("sparse ring fold"), backend::bitness_enabled())?;
    fold.evaluations = evaluations;
    for ((dir, files), (label, private, root)) in streams.into_iter().zip([
        (ROOT_LABEL, key, weights),
        (TRACE_LABEL, trace_key.as_path(), activations),
    ]) {
        let opening = blocks::Opening::read(private)?;
        let image = blocks::commit(
            dir,
            files,
            H / 8,
            label,
            &opening,
            |bytes, blinds, images| {
                if let Some(check) = &mut replay {
                    check.batch(bytes)?;
                }
                fold.batch(bytes, blinds, images)
            },
        )?;
        if !image
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .eq(root[root.len() - 8 * C..].iter().copied())
        {
            return Err("fold root mismatch".into());
        }
    }
    if let Some(check) = replay {
        check.finish()?;
    }
    let blocks = (g.weight_columns() + g.trace_columns()) * BLOCKS_PER_COLUMN;
    fold.finish(blocks as usize)?;
    println!("{{\"bitness\":{report},\"endpoints_replayed\":{joint},\"weight_columns\":{},\"trace_columns\":{},\"blocks\":{blocks},\"folded_data_rings\":{},\"blind_rings\":{},\"choices_replayed\":true,\"roots_checked\":2,\"evaluation_root_replayed\":{bridge},\"image_matched\":true,\"ms\":{:.3}}}", g.weight_columns(), g.trace_columns(), BLOCK_BITS / D, BLIND / D, millis(start));
    Ok(())
}

#[test]
fn folded_image_matches_full_preimage() -> Result<()> {
    use crate::outer::cm_digits;
    use std::path::PathBuf;
    let dir: PathBuf = std::env::temp_dir().join(format!("q4-fold-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let mut rng = Coins::new(&[5; 32]);
    let mut bytes: Vec<_> = (0..(2 * BLOCK_BYTES + 7))
        .map(|_| rng.word() as u8)
        .collect();
    bytes.copy_within(..BLOCK_BYTES, BLOCK_BYTES);
    let parts = [
        Part {
            name: "a".into(),
            bytes: 13,
        },
        Part {
            name: "b".into(),
            bytes: bytes.len() - 13,
        },
    ];
    fs::write(dir.join("a"), &bytes[..13])?;
    fs::write(dir.join("b"), &bytes[13..])?;
    let opening = blocks::Opening::fresh();
    opening.save(&dir)?;
    let mut f = Fold::new(Coins::new(&[8; 32]), false)?;
    let mut all = vec![];
    let image = blocks::commit(
        &dir,
        &parts,
        2 * BLOCK_BYTES,
        ROOT_LABEL,
        &blocks::Opening::read(&dir)?,
        |data, blind, images| {
            all.extend(images.iter().cloned());
            f.batch(data, blind, images)
        },
    )?;
    assert_ne!(all[0], all[1]);
    let mut digits = cm_digits(&all);
    digits.extend(opening.blind(4));
    assert_eq!(
        image,
        crate::ntt::RootKey::new(ROOT_LABEL, digits.len()).commit(&digits, false)
    );
    let folded = f.finish(4)?;
    bytes.resize(4 * BLOCK_BYTES, 0);
    let cols: Vec<_> = bytes
        .chunks_exact(BLOCK_BYTES)
        .enumerate()
        .map(|(i, b)| {
            let mut col: Vec<_> = b
                .iter()
                .flat_map(|x| (0..8).map(move |j| i64::from((x >> j) & 1)))
                .collect();
            col.extend(opening.blind(i));
            col
        })
        .collect();
    let coins = Challenge::batch(&mut Coins::new(&[8; 32]), 4);
    assert_eq!(folded, fold(&cols, &coins, false));
    fs::remove_dir_all(dir)?;
    Ok(())
}
