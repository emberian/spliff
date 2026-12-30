//! Read the original safetensors shards in place. Each request is for
//! complete output rows. Expert-major intervals stay disjoint on disk.
use crate::{
    descriptor::Part,
    model::{bits, Scope},
    Result,
};
use serde_json::Value;
use std::{collections::HashMap, fs::File, io::Read, os::unix::fs::FileExt, path::Path, sync::Arc};

struct Tensor {
    file: Arc<File>,
    offset: u64,
    dtype: String,
    stride: usize,
    rows: usize,
    width: usize,
    quant: usize,
}
pub struct Checkpoint(HashMap<String, Tensor>);
fn num(v: &Value) -> Result<usize> {
    Ok(usize::try_from(v.as_u64().ok_or("safetensors integer")?)?)
}

impl Checkpoint {
    pub fn detect(root: &Path, scope: Scope) -> Result<Option<Self>> {
        if scope != Scope::Full || !root.join("model-00001-of-00033.safetensors").is_file() {
            return Ok(None);
        }
        let layout = scope.parts();
        let names: HashMap<_, _> = layout.iter().map(|p| (p.name.as_str(), p.bytes)).collect();
        let mut tensors = HashMap::new();
        let mut total = 0u64;
        for i in 1..=33 {
            let mut file = File::open(root.join(format!("model-{i:05}-of-00033.safetensors")))?;
            let mut word = [0; 8];
            file.read_exact(&mut word)?;
            let n = u64::from_le_bytes(word);
            if !(2..=16 << 20).contains(&n) {
                return Err("safetensors header size".into());
            }
            let mut buf = vec![0; n as usize];
            file.read_exact(&mut buf)?;
            let h: Value = serde_json::from_slice(&buf)?;
            let file = Arc::new(file);
            let len = file.metadata()?.len();
            for (key, info) in h.as_object().ok_or("safetensors object")? {
                let name = if key == "lm_head.weight" {
                    key.as_str()
                } else if let Some(s) = key.strip_prefix("model.language_model.") {
                    s
                } else {
                    continue;
                };
                let bytes = *names.get(name).ok_or("unexpected text tensor")?;
                let shape = info["shape"].as_array().ok_or("missing shape")?;
                let width = num(shape.last().ok_or("scalar text tensor")?)?;
                let rows =
                    shape[..shape.len() - 1]
                        .iter()
                        .try_fold(1usize, |r, x| -> Result<_> {
                            Ok(r.checked_mul(num(x)?).ok_or("tensor row overflow")?)
                        })?;
                let dtype = info["dtype"].as_str().ok_or("missing dtype")?;
                let size = match dtype {
                    "F32" | "I32" => 4,
                    "BF16" | "F16" => 2,
                    "I64" => 8,
                    _ => return Err("unsupported dtype".into()),
                };
                let quant = if let Some(&scales) = names.get(format!("{name}.scale").as_str()) {
                    if rows != scales / 4 || dtype.starts_with('I') {
                        return Err("wrong row scale shape".into());
                    }
                    bits(&Part {
                        name: name.into(),
                        bytes,
                    })
                } else {
                    0
                };
                let stride = width.checked_mul(size).ok_or("tensor stride")?;
                let span = rows.checked_mul(stride).ok_or("tensor length")?;
                let start = num(&info["data_offsets"][0])? as u64;
                let stop = num(&info["data_offsets"][1])? as u64;
                let out_width = match quant {
                    0 if dtype.starts_with('I') => 8,
                    0 => 4,
                    _ => 1,
                };
                if width == 0
                    || rows == 0
                    || stride > 64 << 20
                    || quant == 4 && width % 2 != 0
                    || (rows * width).checked_mul(out_width)
                        != Some(bytes * if quant == 4 { 2 } else { 1 })
                    || stop.checked_sub(start) != Some(span as u64)
                    || stop > len - 8 - n
                {
                    return Err(format!("wrong tensor geometry: {name}").into());
                }
                let t = Tensor {
                    file: file.clone(),
                    offset: 8 + n + start,
                    dtype: dtype.into(),
                    stride,
                    rows,
                    width,
                    quant,
                };
                if tensors.insert(name.to_string(), t).is_some() {
                    return Err("duplicate text tensor".into());
                }
                total += span as u64;
            }
        }
        if tensors.len() != 1102
            || total != 111036131864
            || layout
                .iter()
                .any(|p| !tensors.contains_key(p.name.trim_end_matches(".scale")))
        {
            return Err("incomplete text inventory".into());
        }
        Ok(Some(Self(tensors)))
    }
    pub fn read_rows(
        &self,
        name: &str,
        offset: usize,
        bytes: usize,
        scales: &mut Vec<u8>,
    ) -> Result<Vec<u8>> {
        self.0
            .get(name)
            .ok_or("unknown tensor")?
            .range(offset, bytes, scales)
    }
}
impl Tensor {
    fn range(&self, offset: usize, bytes: usize, scales: &mut Vec<u8>) -> Result<Vec<u8>> {
        let packed = match self.quant {
            4 => self.width / 2,
            8 => self.width,
            _ if self.dtype.starts_with('I') => 8 * self.width,
            _ => 4 * self.width,
        };
        if !offset.is_multiple_of(packed)
            || !bytes.is_multiple_of(packed)
            || (offset + bytes) / packed > self.rows
        {
            return Err("unaligned tensor range".into());
        }
        let mut out = Vec::with_capacity(bytes);
        let mut first = offset / packed;
        let end = (offset + bytes) / packed;
        while first < end {
            let count = (end - first).min((16 << 20) / self.stride.max(1)).max(1);
            let mut raw = vec![0; count * self.stride];
            self.file
                .read_exact_at(&mut raw, self.offset + (first * self.stride) as u64)?;
            if self.dtype == "I64" {
                out.extend(raw)
            } else if self.dtype == "I32" {
                for b in raw.chunks_exact(4) {
                    out.extend(i64::from(i32::from_le_bytes(b.try_into().unwrap())).to_le_bytes())
                }
            } else {
                let mut scratch = vec![0f32; self.width];
                for row in raw.chunks_exact(self.stride) {
                    for (x, b) in scratch
                        .iter_mut()
                        .zip(row.chunks_exact(self.stride / self.width))
                    {
                        *x = match self.dtype.as_str() {
                            "F32" => f32::from_le_bytes(b.try_into().unwrap()),
                            "BF16" => half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32(),
                            _ => half::f16::from_le_bytes(b.try_into().unwrap()).to_f32(),
                        };
                        if !x.is_finite() {
                            return Err("nonfinite raw tensor".into());
                        }
                    }
                    if self.quant == 0 {
                        for v in &scratch {
                            out.extend(v.to_le_bytes())
                        }
                    } else {
                        quantize(&scratch, self.quant, &mut out, scales)
                    }
                }
            }
            first += count;
        }
        Ok(out)
    }
}
fn quantize(row: &[f32], width: usize, out: &mut Vec<u8>, scales: &mut Vec<u8>) {
    let limit = if width == 4 { 7.0 } else { 127.0 };
    let scale = row.iter().map(|x| x.abs()).fold(0., f32::max) / limit;
    let scale = if scale == 0. { 1. } else { scale };
    scales.extend(scale.to_le_bytes());
    let q = |x: f32| (x / scale).round_ties_even().clamp(-limit, limit) as i8 as u8;
    if width == 4 {
        out.extend(row.chunks_exact(2).map(|a| (q(a[0]) & 15) | (q(a[1]) << 4)))
    } else {
        out.extend(row.iter().copied().map(q))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quantizer_and_scale_order() {
        let mut data = vec![];
        let mut scales = vec![];
        quantize(&[-7., 7., -2.5, 3.5], 4, &mut data, &mut scales);
        quantize(&[0., 0.], 4, &mut data, &mut scales);
        quantize(&[-254., 254.], 8, &mut data, &mut scales);
        assert_eq!(data, [0x79, 0x4e, 0, 129, 127]);
        assert_eq!(
            scales,
            [1f32, 1., 2.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }
}
