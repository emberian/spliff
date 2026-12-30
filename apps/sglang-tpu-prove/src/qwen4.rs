//! Offline commitment to the pinned Qwen4 text checkpoint. The ordinary
//! SPINT4-3 verifier does not implement this graph. Keep the wire domains
//! disjoint, including for weights with equal padded column counts.
pub mod choices;
use crate::{
    backend, metal, millis,
    ntt::{hide, Key, RootKey, BLIND, C},
    outer::{cm_digits, Root},
    save, Result,
};
use qwen4_wasm_verify::descriptor::{header, layout, Part};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
    time::Instant,
};

const H: usize = 1 << 24; // bits per column
const BATCH: usize = 32;
const ROOT_LABEL: &str = "qwen4/text/weights/v1";

pub fn describe() {
    for part in layout() {
        println!("{}\t{}", part.bytes, part.name);
    }
}

fn private_words(writer: &mut impl Write, values: &[i64]) -> Result<()> {
    for &v in values {
        writer.write_all(&i16::try_from(v)?.to_le_bytes())?;
    }
    Ok(())
}

// The bit index in this layout is 8 * byte_offset + little_endian_bit.
// A file can cross any number of batch boundaries. Only the last column
// is padded. Blinders and root opening data stay in the private directory.
fn validate(src: &Path) -> Result<Vec<Part>> {
    if !cfg!(all(
        target_os = "linux",
        target_endian = "little",
        target_pointer_width = "64"
    )) {
        return Err("requires a 64-bit little-endian Linux prover".into());
    }
    let parts = layout();
    for p in &parts {
        let meta = fs::symlink_metadata(src.join(&p.name))?;
        if !meta.is_file() || meta.len() != p.bytes as u64 {
            return Err(format!("invalid tensor file {}", p.name).into());
        }
    }
    Ok(parts)
}

fn stream(
    src: &Path,
    parts: &[Part],
    mut fill: impl FnMut(&mut Vec<i64>) -> Result<()>,
    mut consume: impl FnMut(&[i64]) -> Result<()>,
) -> Result<(usize, usize)> {
    let key = Key::new("qwen4/text/bit columns/v1", H + BLIND);
    let bytes: usize = parts.iter().map(|p| p.bytes).sum();
    let columns = bytes.div_ceil(H / 8);

    let mut buf = vec![0u8; BATCH * H / 8];
    let mut used = 0;
    let mut commit = |buf: &[u8]| -> Result<()> {
        let words: Vec<u32> = buf
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut blinds = vec![vec![]; buf.len() / (H / 8)];
        for blind in &mut blinds {
            fill(blind)?;
        }
        consume(&cm_digits(&metal::commit(&key, &words, &blinds, None)))?;
        Ok(())
    };
    for p in parts {
        let mut input = File::open(src.join(&p.name))?;
        let mut left = p.bytes;
        while left != 0 {
            let count = left.min(buf.len() - used);
            input.read_exact(&mut buf[used..used + count])?;
            used += count;
            left -= count;
            if used == buf.len() {
                commit(&buf)?;
                used = 0;
            }
        }
        if input.read(&mut [0u8])? != 0 {
            return Err("tensor grew during setup".into());
        }
    }
    if used != 0 {
        let end = used.next_multiple_of(H / 8);
        buf[used..end].fill(0);
        commit(&buf[..end])?;
    }
    Ok((columns, bytes))
}

pub fn setup(src: &Path, dest: &Path) -> Result<()> {
    backend::require_gpu_commit()?;
    let parts = validate(src)?;
    fs::DirBuilder::new().mode(0o700).create(dest)?;
    let file = fs::OpenOptions::new()
        .mode(0o600)
        .create_new(true)
        .write(true)
        .open(dest.join("private"))?;
    let mut writer = BufWriter::new(file);
    let mut public = header(&parts);
    let start = Instant::now();
    let mut digits = Vec::with_capacity(
        parts.iter().map(|p| p.bytes).sum::<usize>().div_ceil(H / 8) * 4 * C + BLIND,
    );
    let (columns, bytes) = stream(
        src,
        &parts,
        |blind| {
            hide(blind);
            private_words(&mut writer, blind)
        },
        |batch| {
            digits.extend_from_slice(batch);
            Ok(())
        },
    )?;
    assert_eq!(digits.len(), columns * 4 * C);
    let root = Root::seal(ROOT_LABEL, digits, true);
    let offline_ms = millis(start);
    private_words(&mut writer, &root.data)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    for word in root.image {
        public.extend(word.to_le_bytes());
    }
    let size = save(&dest.join("qwen4_35b.model"), &public)?;
    println!("{{\"offline_ms\":{offline_ms:.3},\"model_bytes\":{size},\"weight_stream_bytes\":{bytes},\"columns\":{columns},\"kernels\":{}}}", backend::report());
    Ok(())
}

fn read_words(reader: &mut impl Read, n: usize) -> Result<Vec<i64>> {
    let mut bytes = vec![0; n * 2];
    reader.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(2)
        .map(|a| i16::from_le_bytes([a[0], a[1]]) as i64)
        .collect())
}

// Private replay, not a public inference proof. Read the original blinders
// and compare every column with the saved root preimage. The driver leaves
// the outer operation on the host to cross-check the JAX root.
pub fn check_opening(src: &Path, dest: &Path) -> Result<()> {
    let parts = validate(src)?;
    let start = Instant::now();
    let public = fs::read(dest.join("qwen4_35b.model"))?;
    let prefix = header(&parts);
    if public.len() != prefix.len() + 8 * C || !public.starts_with(&prefix) {
        return Err("invalid public model".into());
    }
    let columns = parts.iter().map(|p| p.bytes).sum::<usize>().div_ceil(H / 8);
    let path = dest.join("private");
    let mut reader = BufReader::new(File::open(&path)?);
    let mut stored = BufReader::new(File::open(&path)?);
    stored.seek(SeekFrom::Start((columns * BLIND * 2) as u64))?;
    let mut digits = Vec::with_capacity(columns * 4 * C + BLIND);
    stream(
        src,
        &parts,
        |blind| {
            *blind = read_words(&mut reader, BLIND)?;
            Ok(())
        },
        |batch| {
            let expected = read_words(&mut stored, batch.len())?;
            if batch != expected {
                return Err("column opening mismatch".into());
            }
            digits.extend_from_slice(batch);
            Ok(())
        },
    )?;
    // Four digits times seven rank rings is a multiple of four rings.
    if digits.len() != columns * 4 * C {
        return Err("column count mismatch".into());
    }
    digits.extend(read_words(&mut stored, BLIND)?);
    if stored.read(&mut [0])? != 0 {
        return Err("trailing opening bytes".into());
    }
    let image = RootKey::new(ROOT_LABEL, digits.len()).commit(&digits, true);
    let mut reconstructed = prefix;
    for word in image {
        reconstructed.extend(word.to_le_bytes());
    }
    if public != reconstructed {
        return Err("root opening mismatch".into());
    }
    println!(
        "{{\"private_opening_ms\":{:.3},\"columns\":{columns},\"kernels\":{}}}",
        millis(start),
        backend::report()
    );
    Ok(())
}

#[test]
fn full_layout() {
    let parts = layout();
    let names: std::collections::BTreeSet<_> = parts.iter().map(|p| &p.name).collect();
    assert_eq!(names.len(), parts.len());
    assert_eq!(
        names.iter().filter(|s| !s.ends_with(".scale")).count(),
        1102
    );
    assert_eq!(header(&parts).len() + 8 * C, 14_404);
    assert_eq!(
        parts
            .iter()
            .filter(|p| p.name.contains(".experts.") && !p.name.ends_with(".scale"))
            .map(|p| p.bytes)
            .sum::<usize>(),
        40 * 256 * 3 * 512 * 2048 / 2
    );
    assert!(!header(&parts).starts_with(b"SPINT4-3"));
}
