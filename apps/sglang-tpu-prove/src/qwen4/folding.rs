//! Private consistency check of a streamed sparse-ring opening. The inner
//! key covers a whole column. Only the outer digit roots use 256-ring blocks.
use super::{
    bitness, read_words, scan, trace_parts, validate, Part, BATCH, H, ROOT_LABEL, TRACE_LABEL,
};
use crate::{
    backend,
    field::{mul, red, P},
    millis,
    ntt::{fold, Challenge, Key, RootKey, BLIND, C, D},
    transcript::Tape,
    Result,
};
use qwen4_wasm_verify::{descriptor::header, parse_request, prepare_verifier};
use std::{
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

struct Opening<'a> {
    dir: &'a Path,
    parts: Vec<Part>,
    private: BufReader<File>,
    root: Vec<u8>,
    columns: usize,
}

impl<'a> Opening<'a> {
    fn new(dir: &'a Path, parts: Vec<Part>, key: &Path, file: &str, prefix: &[u8]) -> Result<Self> {
        let columns = parts.iter().map(|p| p.bytes).sum::<usize>().div_ceil(H / 8);
        let root = fs::read(key.join(file))?;
        if !root.starts_with(prefix) || root.len() != prefix.len() + C * 8 {
            return Err("invalid opening header".into());
        }
        let private = BufReader::new(File::open(key.join("private"))?);
        Ok(Self {
            dir,
            parts,
            private,
            root,
            columns,
        })
    }

    // The offline root stores balanced radix-65536 digits of NTT images,
    // followed by its own blinding rings. Check that preimage separately.
    fn accumulate(
        &mut self,
        label: &str,
        coins: &[Challenge],
        image: &mut [u64],
        blind: &mut [i64],
        replay: &mut Option<bitness::Replay>,
    ) -> Result<()> {
        if self.columns != coins.len() {
            return Err("wrong fold geometry".into());
        }
        self.private
            .seek(SeekFrom::Start((self.columns * BLIND * 2) as u64))?;
        let digits = read_words(&mut self.private, self.columns * 4 * C + BLIND)?;
        if self.private.read(&mut [0])? != 0 {
            return Err("trailing private opening data".into());
        }
        let expected = &self.root[self.root.len() - C * 8..];
        let root = RootKey::new(label, digits.len()).commit(&digits, true);
        if !root
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .eq(expected.iter().copied())
        {
            return Err("fold root mismatch".into());
        }
        for (col, coin) in digits.chunks_exact(4 * C).zip(coins) {
            accumulate_image(image, col, coin)?;
        }
        drop(digits);
        self.private.rewind()?;
        let mut start = 0;
        scan(self.dir, &self.parts, H / 8, BATCH, |bits| {
            let count = bits.len() / (H / 8);
            let challenges = &coins[start..start + count];
            let blinds: Vec<_> = (0..count)
                .map(|_| read_words(&mut self.private, BLIND))
                .collect::<Result<_>>()?;
            if let Some(check) = replay {
                check.batch(bits)?;
            }
            backend::column_batch(bits, challenges)?;
            for (a, b) in blind.iter_mut().zip(fold(&blinds, challenges, false)) {
                *a += b;
            }
            start += count;
            Ok(())
        })?;
        if start != self.columns {
            return Err("incomplete column fold".into());
        }
        Ok(())
    }
}

fn accumulate_image(out: &mut [u64], col: &[i64], coin: &Challenge) -> Result<()> {
    for (j, (a, digits)) in out.iter_mut().zip(col.chunks_exact(4)).enumerate() {
        let x = digits
            .iter()
            .rev()
            .fold(0i128, |v, &d| (v << 16) + i128::from(d));
        if !(0..i128::from(P)).contains(&x) {
            return Err("noncanonical column image".into());
        }
        *a = red(*a + mul(coin.freq[j % D], x as u64));
    }
    Ok(())
}

pub fn audit(src: &Path, key: &Path, trace: &Path, request: &Path, joint: bool) -> Result<()> {
    let start = Instant::now();
    let parts = validate(src)?;
    let prefix = header(&parts);
    let mut weights = Opening::new(src, parts, key, "qwen4_35b.model", &prefix)?;
    let (parts, prefix) = trace_parts(trace)?;
    let mut activations = Opening::new(trace, parts, &trace.join("key"), "trace.root", &prefix)?;
    let request = fs::read(request)?;
    prepare_verifier(&weights.root).ok_or("invalid model")?;
    parse_request(&request).ok_or("invalid request")?;
    let mut tr = Tape::new(None, &weights.root, &request);
    tr.seed(if joint {
        "qwen4/text/private joint reduction/v1"
    } else {
        "qwen4/text/private column fold/v1"
    });
    tr.raw(&mut activations.root)?;
    let (mut replay, report) = if joint {
        let (check, info) = bitness::check(
            &mut tr,
            &[(src, &weights.parts), (trace, &activations.parts)],
        )?;
        (Some(check), info)
    } else {
        (None, "null".to_owned())
    };
    let columns = weights.columns + activations.columns;
    let coins = Challenge::batch(&mut tr.coins("sparse ring fold"), columns);
    let (left, right) = coins.split_at(weights.columns);
    let mut image = vec![0; C];
    let mut blind = vec![0; BLIND];
    backend::column_init(H)?;
    weights.accumulate(ROOT_LABEL, left, &mut image, &mut blind, &mut replay)?;
    activations.accumulate(TRACE_LABEL, right, &mut image, &mut blind, &mut replay)?;
    if let Some(check) = replay {
        check.finish()?;
    }
    let mut z = backend::column_end(H, 48 * columns as i64)?;
    z.append(&mut blind);
    let key = Key::new(super::COLUMN_LABEL, H + BLIND);
    if key.commit(&z) != image {
        return Err("folded opening mismatch".into());
    }
    println!("{{\"bitness\":{report},\"endpoints_replayed\":{joint},\"weight_columns\":{},\"trace_columns\":{},\"folded_data_rings\":{},\"blind_rings\":{},\"roots_checked\":2,\"image_matched\":true,\"ms\":{:.3}}}", weights.columns, activations.columns, H / D, BLIND / D, millis(start));
    Ok(())
}

#[test]
fn folded_image_matches_full_preimage() -> Result<()> {
    use crate::{outer::cm_digits, transcript::Coins};
    let mut rng = Coins::new(&[5; 32]);
    let key = Key::new(super::COLUMN_LABEL, 2 * D + BLIND);
    let mut cols = Vec::new();
    let coins = Challenge::batch(&mut rng, 5);
    let mut expected = vec![0; C];
    for coin in &coins {
        let mut v: Vec<_> = (0..2 * D).map(|_| (rng.word() & 1) as i64).collect();
        crate::ntt::hide(&mut v);
        let digits = cm_digits(&[key.commit(&v)]);
        accumulate_image(&mut expected, &digits, coin)?;
        cols.push(v);
    }
    let mut z = fold(&cols, &coins, false);
    assert_eq!(key.commit(&z), expected);
    z[255] += 1;
    assert_ne!(key.commit(&z), expected);
    z[255] -= 1;
    z[2 * D] += 1;
    assert_ne!(key.commit(&z), expected);
    Ok(())
}
