//! Private replay for constraints that can be checked from the current trace.
use super::{score, wiring};
use crate::{descriptor::TracePlan, q4_choice_template::VOCAB, Result};
use crate::{
    positive_cone::{Cone, Mode},
    qwen4::choices::check,
};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

fn read(file: &mut File, offset: u64, n: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; n];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn scales(bytes: &[u8]) -> Result<Vec<f32>> {
    bytes
        .chunks_exact(4)
        .map(|w| {
            let v = f32::from_le_bytes(w.try_into().unwrap());
            if !v.is_finite() || v <= 0.0 {
                return Err("invalid quantization scale".into());
            }
            Ok(v)
        })
        .collect()
}

fn compare(src: &[u8], dst: &[u8], width: usize, ranks: usize) -> Result<()> {
    if src.len() != 64 * width
        || dst.len() != ranks * src.len()
        || src
            .chunks_exact(width)
            .zip(dst.chunks_exact(width * ranks))
            .any(|(x, ys)| ys.chunks_exact(width).any(|y| x != y))
    {
        return Err("inconsistent projection inputs".into());
    }
    Ok(())
}

pub fn inputs(file: &mut File, plan: &TracePlan) -> Result<()> {
    for edge in wiring::copies(plan) {
        let width = edge.source.width as usize;
        let a = read(file, edge.source.inputs, 64 * width)?;
        let b = read(file, edge.target.inputs, 64 * width * edge.ranks)?;
        compare(&a, &b, width, edge.ranks)?;
        let sa = read(file, edge.source.input_scales, 64 * 4)?;
        let sb = read(file, edge.target.input_scales, 64 * 4)?;
        compare(&sa, &sb, 4, 1)?;
    }
    for m in &plan.projections {
        let n = if m.name.ends_with(".experts.down_proj") {
            512
        } else {
            64
        };
        scales(&read(file, m.input_scales, n * 4)?)?;
    }
    Ok(())
}

// Keep one public circuit per worker. Reuse its storage for the private
// values of each score without allocating a circuit for the vocabulary.
fn score_row(products: &[u8], weights: &[f32], input: f32, scores: &[u8]) -> Result<()> {
    if products.len() != 4 * weights.len() || products.len() != scores.len() {
        return Err("score row width".into());
    }
    let valid = products
        .par_chunks_exact(4)
        .zip(weights)
        .zip(scores.par_chunks_exact(4))
        .with_min_len(1024)
        .map_init(
            || {
                let (mut c, ports) = score::template();
                c.mode = Mode::Values;
                (c, ports)
            },
            |(c, ports): &mut (Cone, score::Ports), ((prod, &weight), got)| {
                let dot = i32::from_le_bytes(prod.try_into().unwrap());
                let raw = u32::from_le_bytes(got.try_into().unwrap());
                c.values.clear();
                if score::build(c, dot, weight.to_bits(), input.to_bits()).is_none()
                    || c.cells.len() != c.values.len()
                    || check(c).is_err()
                {
                    return false;
                }
                let read = |w: crate::positive_cone::Wire| c.values[w.i as usize];
                read(ports.dot) == dot
                    && read(ports.weight) as u32 == weight.to_bits()
                    && read(ports.input) as u32 == input.to_bits()
                    && read(ports.sign) as u32 == raw >> 31
                    && read(ports.magnitude) as u32 == raw & 0x7fff_ffff
            },
        )
        .all(|ok| ok);
    if !valid {
        return Err("greedy score disagrees with lm_head circuit".into());
    }
    Ok(())
}

pub fn scores(weights: &Path, trace: &Path, plan: &TracePlan) -> Result<()> {
    let head = plan.projections.last().ok_or("missing lm_head")?;
    if head.name != "lm_head" || head.rows as usize != VOCAB {
        return Err("wrong lm_head geometry".into());
    }
    let mut file = File::open(trace.join("projections"))?;
    let mut scale = File::open(weights.join("lm_head.weight.scale"))?;
    let rows = scales(&read(&mut scale, 0, VOCAB * 4)?)?;
    let input = scales(&read(&mut file, head.input_scales, 64 * 4)?)?;
    for (i, &x) in input[47..63].iter().enumerate() {
        let bytes = 4 * VOCAB;
        let products = read(&mut file, head.products + ((i + 47) * bytes) as u64, bytes)?;
        let scores = read(&mut file, plan.scores + (i * bytes) as u64, bytes)?;
        score_row(&products, &rows, x, &scores)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_selected_copy_including_the_last() -> Result<()> {
        let src: Vec<u8> = (0..128).collect();
        let mut dst: Vec<u8> = src.chunks_exact(2).flat_map(|x| x.repeat(8)).collect();
        compare(&src, &dst, 2, 8)?;
        *dst.last_mut().unwrap() ^= 1;
        assert!(compare(&src, &dst, 2, 8).is_err());
        assert!(compare(&src, &dst[..100], 2, 8).is_err());
        Ok(())
    }

    #[test]
    fn exact_score_encoding() -> Result<()> {
        let dot = [(-3i32).to_le_bytes(), 16_777_217i32.to_le_bytes()].concat();
        let mut values = [(-0.75f32).to_le_bytes(), 8_388_608f32.to_le_bytes()].concat();
        score_row(&dot, &[0.5, 1.0], 0.5, &values)?;
        assert!(score_row(&dot, &[0.5, 2.0], 0.5, &values).is_err());
        assert!(score_row(&dot, &[0.5, 1.0], 0.25, &values).is_err());
        values[0] ^= 1;
        assert!(score_row(&dot, &[0.5, 1.0], 0.5, &values).is_err());
        for x in [0., -1., f32::NAN, f32::INFINITY] {
            assert!(scales(&x.to_le_bytes()).is_err());
        }
        Ok(())
    }
}
