//! Offline commitment to the pinned Qwen4 text checkpoint. The ordinary
//! SPINT4-3 verifier does not implement this graph. Keep the wire domains
//! disjoint, including for weights with equal padded column counts.
pub mod bitness;
pub(crate) mod blocks;
pub mod choice_reduction;
pub mod choices;
pub mod folding;
pub mod packet;
pub mod products;
use crate::{backend, millis, ntt::C, save, Result};
use qwen4_wasm_verify::descriptor::{
    geometry, header, layout, Part, BLOCKS_PER_COLUMN, COLUMN_BYTES, ROOT_LABEL, TRACE_LABEL,
};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    os::unix::fs::DirBuilderExt,
    path::Path,
    time::Instant,
};

const H: usize = COLUMN_BYTES as usize * 8;

pub fn describe() {
    for part in layout() {
        println!("{}\t{}", part.bytes, part.name);
    }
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

pub(crate) fn scan(
    src: &Path,
    parts: &[Part],
    column: usize,
    batch: usize,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut buf = vec![0u8; batch * column];
    let mut used = 0;
    for p in parts {
        let mut input = File::open(src.join(&p.name))?;
        let mut left = p.bytes;
        while left != 0 {
            let count = left.min(buf.len() - used);
            input.read_exact(&mut buf[used..used + count])?;
            used += count;
            left -= count;
            if used == buf.len() {
                visit(&buf)?;
                used = 0;
            }
        }
        if input.read(&mut [0u8])? != 0 {
            return Err("tensor grew during setup".into());
        }
    }
    if used != 0 {
        let end = used.next_multiple_of(column);
        buf[used..end].fill(0);
        visit(&buf[..end])?;
    }
    Ok(())
}

pub fn setup(src: &Path, dest: &Path) -> Result<()> {
    let parts = validate(src)?;
    let prefix = header(&parts);
    seal(src, dest, &parts, ROOT_LABEL, prefix)
}

// Projection rows and choice witnesses are private, including the row order.
// Bind both lengths so a zero-padded tail cannot change their boundaries.
pub fn describe_trace() {
    let g = geometry(&layout());
    for (at, bytes) in g.trace.headers {
        let hex: String = bytes.iter().map(|x| format!("{x:02x}")).collect();
        println!("{at}\t{hex}");
    }
}

fn trace_parts(src: &Path) -> Result<(Vec<Part>, Vec<u8>)> {
    let mut header = b"Q4TRACE2".to_vec();
    let mut parts = Vec::new();
    let expected = geometry(&layout());
    for (name, bytes) in [
        ("projections", expected.projection_bytes),
        ("choices", expected.choice_bytes),
    ] {
        let meta = fs::symlink_metadata(src.join(name))?;
        if !meta.is_file() || meta.len() != bytes {
            return Err("invalid private trace file".into());
        }
        header.extend(meta.len().to_le_bytes());
        parts.push(Part {
            name: name.to_owned(),
            bytes: meta.len() as usize,
        });
    }
    let mut input = File::open(src.join("projections"))?;
    for (at, expected) in &expected.trace.headers {
        input.seek(SeekFrom::Start(*at))?;
        let mut got = vec![0; expected.len()];
        input.read_exact(&mut got)?;
        if got != *expected {
            return Err("projection record layout mismatch".into());
        }
    }
    crate::qwen4_full::replay::inputs(&mut input, &expected.trace)?;
    Ok((parts, header))
}

pub fn check_wiring(src: &Path, trace: &Path, request: &Path) -> Result<()> {
    let g = geometry(&validate(src)?);
    let ids = qwen4_wasm_verify::parse_request(&fs::read(request)?).ok_or("request")?;
    trace_parts(trace)?;
    choices::check_trace(trace, &g.trace, &ids)?;
    crate::qwen4_full::replay::scores(src, trace, &g.trace)?;
    let edges = crate::qwen4_full::wiring::copies(&g.trace);
    let inputs: usize = edges
        .iter()
        .map(|e| e.source.width as usize * 64 * e.ranks)
        .sum();
    println!("{{\"input_bytes_checked\":{inputs},\"scale_copies_checked\":{},\"scores_checked\":{},\"proof\":null}}",
        edges.len() * 64, 16 * crate::q4_choice_template::VOCAB);
    Ok(())
}

pub fn commit_trace(src: &Path, dest: &Path) -> Result<()> {
    let (parts, prefix) = trace_parts(src)?;
    seal(src, dest, &parts, TRACE_LABEL, prefix)
}

fn seal(
    src: &Path,
    dest: &Path,
    parts: &[Part],
    label: &'static str,
    mut public: Vec<u8>,
) -> Result<()> {
    fs::DirBuilder::new().mode(0o700).create(dest)?;
    let start = Instant::now();
    let opening = blocks::Opening::fresh();
    let bytes = parts.iter().map(|p| p.bytes).sum::<usize>();
    let columns = bytes.div_ceil(H / 8);
    let blocks = columns as u64 * BLOCKS_PER_COLUMN;
    let image = blocks::commit(src, parts, H / 8, label, &opening, |_, _, _| Ok(()))?;
    opening.save(dest)?;
    let offline_ms = millis(start);
    for word in image {
        public.extend(word.to_le_bytes());
    }
    if label == TRACE_LABEL {
        save(&dest.join("trace.root"), &public)?;
        println!("{{\"commit_ms\":{offline_ms:.3},\"trace_bytes\":{bytes},\"columns\":{columns},\"blocks\":{blocks},\"kernels\":{}}}", backend::report());
        return Ok(());
    }
    let size = save(&dest.join("qwen4_35b.model"), &public)?;
    println!("{{\"offline_ms\":{offline_ms:.3},\"model_bytes\":{size},\"weight_stream_bytes\":{bytes},\"columns\":{columns},\"blocks\":{blocks},\"kernels\":{}}}", backend::report());
    Ok(())
}

// Recompute every blinded block and the ordered outer root.
pub fn check_opening(src: &Path, dest: &Path) -> Result<()> {
    let parts = validate(src)?;
    let start = Instant::now();
    let public = fs::read(dest.join("qwen4_35b.model"))?;
    let prefix = header(&parts);
    if public.len() != prefix.len() + 8 * C || !public.starts_with(&prefix) {
        return Err("invalid public model".into());
    }
    let columns = parts.iter().map(|p| p.bytes).sum::<usize>().div_ceil(H / 8);
    let blocks = columns as u64 * BLOCKS_PER_COLUMN;
    let opening = blocks::Opening::read(dest)?;
    let image = blocks::commit(src, &parts, H / 8, ROOT_LABEL, &opening, |_, _, _| Ok(()))?;
    let mut reconstructed = prefix;
    for word in image {
        reconstructed.extend(word.to_le_bytes());
    }
    if public != reconstructed {
        return Err("root opening mismatch".into());
    }
    println!(
        "{{\"private_opening_ms\":{:.3},\"columns\":{columns},\"blocks\":{blocks},\"kernels\":{}}}",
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
