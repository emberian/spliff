//! Public preprocessing and standalone integer claims for Unsloth UD-Q4_K_M.
//! The GGUF shards stay immutable. `verifier()` reads `ud-q4km.pub` (checked
//! against the pinned catalog digest) and, for `Scope::Layer`, reads the 27
//! active expert and shared weight slices from the GGUF shards. It binds the
//! verified integer fields to projection rows through fixed-address Shout
//! ROMs without opening a trace or running inference. Routing scores and
//! deduplicated activation blocks are public. Floating-point ops stay external.
use crate::{Result, Witness};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

pub(crate) mod blocks;
mod catalog;
mod integer;
pub use integer::IntegerBank;
mod circuit;
mod trace;
pub(crate) use catalog::is_pinned_catalog;
pub use catalog::setup;
pub use circuit::{verifier, verifier_for_statement, witness, Scope};
pub use trace::audit;

pub const REVISION: &str = "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda";
pub(crate) const SHA256: [&str; 2] = [
    "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
];
const LAYERS: usize = 40;
const EXPERTS: usize = 256;
const ACTIVE: usize = 8;
const PROJECTIONS: [&str; 3] = ["gate", "up", "down"];
const SHARED: usize = EXPERTS;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u32)]
pub(crate) enum Kind {
    F32 = 0,
    F16 = 1,
    Q8 = 8,
    Q4 = 12,
    Q5 = 13,
    Q6 = 14,
    Iq4Nl = 20,
    Iq4Xs = 23,
    Bf16 = 30,
}

impl Kind {
    pub(crate) fn parse(id: u32) -> Result<Self> {
        use Kind::*;
        Ok(match id {
            0 => F32,
            1 => F16,
            8 => Q8,
            12 => Q4,
            13 => Q5,
            14 => Q6,
            20 => Iq4Nl,
            23 => Iq4Xs,
            30 => Bf16,
            _ => return Err(format!("unsupported GGML type {id}").into()),
        })
    }

    pub(crate) fn layout(self) -> (usize, usize) {
        use Kind::*;
        match self {
            F32 => (1, 4),
            F16 | Bf16 => (1, 2),
            Q8 => (32, 34),
            Q4 => (256, 144),
            Q5 => (256, 176),
            Q6 => (256, 210),
            Iq4Nl => (32, 18),
            Iq4Xs => (256, 136),
        }
    }
}

struct Header<R>(R);
impl<R: Read + Seek> Header<R> {
    fn int<const N: usize>(&mut self) -> Result<u64> {
        let mut buf = [0; 8];
        self.0.read_exact(&mut buf[..N])?;
        Ok(u64::from_le_bytes(buf))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.int::<8>()?;
        if n > 1 << 20 {
            return Err("oversized GGUF string".into());
        }
        let mut bytes = vec![0; n as usize];
        self.0.read_exact(&mut bytes)?;
        Ok(String::from_utf8(bytes)?)
    }

    fn value(&mut self, ty: u64, name: &str) -> Result<String> {
        let width = |tag| match tag {
            0 | 1 | 7 => Ok(1),
            2 | 3 => Ok(2),
            4..=6 => Ok(4),
            10..=12 => Ok(8),
            _ => Err("invalid GGUF metadata type"),
        };
        if ty == 8 {
            return self.string();
        }
        if ty == 9 {
            let elem = self.int::<4>()?;
            let n = self.int::<8>()?;
            if n > 1 << 24 {
                return Err("oversized GGUF array".into());
            }
            // Keep the small hash/config arrays needed by the full text graph.
            if name.starts_with("qwen4exp.") && n <= 64 && matches!(elem, 5 | 7 | 10) {
                let mut values = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    values.push(match elem {
                        5 => self.int::<4>()?,
                        7 => self.int::<1>()?,
                        _ => self.int::<8>()?,
                    });
                }
                return Ok(serde_json::to_string(&values)?);
            }
            if elem == 8 {
                for _ in 0..n {
                    let len = self.int::<8>()?;
                    if len > 1 << 24 {
                        return Err("oversized array item".into());
                    }
                    self.0.seek_relative(len as i64)?;
                }
            } else {
                self.0.seek(SeekFrom::Current((n * width(elem)?) as i64))?;
            }
            return Ok(format!("array[{n}] type {elem}"));
        }
        let mut buf = [0; 8];
        self.0.read_exact(&mut buf[..width(ty)? as usize])?;
        let value = u64::from_le_bytes(buf);
        Ok(match ty {
            6 => f32::from_bits(value as u32).to_string(),
            12 => f64::from_bits(value).to_string(),
            _ => value.to_string(),
        })
    }
}

#[derive(Debug)]
pub(crate) struct Tensor {
    pub(crate) kind: Kind,
    pub(crate) dims: Vec<usize>,
    pub(crate) offset: u64,
    pub(crate) bytes: usize,
    pub(crate) shard: usize,
}

pub(crate) struct Model {
    pub(crate) paths: [PathBuf; 2],
    pub(crate) tensors: BTreeMap<String, Tensor>,
    pub(crate) metadata: [BTreeMap<String, String>; 2],
}

impl Model {
    pub(crate) fn paths(root: &Path) -> [PathBuf; 2] {
        std::array::from_fn(|i| {
            root.join(format!(
                "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-{:05}-of-00002.gguf",
                i + 1
            ))
        })
    }

    pub(crate) fn open(root: &Path) -> Result<Self> {
        let mut m = Self {
            paths: Self::paths(root),
            tensors: BTreeMap::new(),
            metadata: Default::default(),
        };
        for i in 0..2 {
            let f = File::open(&m.paths[i])?;
            let len = f.metadata()?.len();
            m.header(i, BufReader::with_capacity(1 << 20, f), len)?;
        }
        for (k, v) in [
            ("general.architecture", "qwen4exp"),
            ("qwen4exp.block_count", "41"),
            ("qwen4exp.nextn_predict_layers", "1"),
            ("qwen4exp.expert_count", "256"),
            ("qwen4exp.expert_used_count", "8"),
            ("qwen4exp.embedding_length", "2048"),
        ] {
            if m.metadata[0].get(k).map(String::as_str) != Some(v) {
                return Err(format!("unexpected {k}").into());
            }
        }
        if m.tensors.len() != 912 {
            return Err("unexpected tensor count".into());
        }
        Ok(m)
    }

    fn header(&mut self, shard: usize, reader: impl Read + Seek, len: u64) -> Result<()> {
        let mut h = Header(reader);
        if h.int::<4>()? != u64::from(u32::from_le_bytes(*b"GGUF")) || h.int::<4>()? != 3 {
            return Err("expected little-endian GGUF v3".into());
        }
        let (n, k) = (h.int::<8>()?, h.int::<8>()?);
        if n > 4096 || k > 4096 {
            return Err("unexpected GGUF directory size".into());
        }
        let meta = &mut self.metadata[shard];
        for _ in 0..k {
            let name = h.string()?;
            let ty = h.int::<4>()?;
            let value = h.value(ty, &name)?;
            if meta.insert(name, value).is_some() {
                return Err("duplicate GGUF metadata".into());
            }
        }
        let number = |key: &str| -> Result<u64> {
            Ok(meta.get(key).ok_or("missing split metadata")?.parse()?)
        };
        if number("split.no")? != shard as u64
            || number("split.count")? != 2
            || number("split.tensors.count")? != 912
        {
            return Err("unexpected GGUF split".into());
        }
        let align = meta
            .get("general.alignment")
            .map(|s| s.parse::<u64>())
            .transpose()?
            .unwrap_or(32);
        if !align.is_power_of_two() || align > 65536 {
            return Err("bad GGUF alignment".into());
        }
        let mut pending = Vec::new();
        for _ in 0..n {
            let name = h.string()?;
            let rank = h.int::<4>()?;
            if !(1..=4).contains(&rank) {
                return Err("bad tensor rank".into());
            }
            let mut dims = vec![];
            for _ in 0..rank {
                dims.push(usize::try_from(h.int::<8>()?)?);
            }
            let kind = Kind::parse(h.int::<4>()? as u32)?;
            let offset = h.int::<8>()?;
            let (width, size) = kind.layout();
            if dims.contains(&0) || dims[0] % width != 0 || offset % align != 0 {
                return Err("bad tensor shape or alignment".into());
            }
            let bytes = dims
                .iter()
                .skip(1)
                .try_fold(dims[0] / width, |a, &b| a.checked_mul(b))
                .and_then(|n| n.checked_mul(size))
                .ok_or("tensor size overflow")?;
            pending.push((
                name,
                Tensor {
                    kind,
                    dims,
                    offset,
                    bytes,
                    shard,
                },
            ));
        }
        let base =
            h.0.stream_position()?
                .checked_next_multiple_of(align)
                .ok_or("directory overflow")?;
        let mut end = base;
        pending.sort_by_key(|(_, t)| t.offset);
        for (name, mut t) in pending {
            t.offset = t.offset.checked_add(base).ok_or("tensor offset overflow")?;
            if t.offset < end {
                return Err("overlapping tensors".into());
            }
            end = t
                .offset
                .checked_add(t.bytes as u64)
                .filter(|&v| v <= len)
                .ok_or("truncated tensor")?;
            if self.tensors.insert(name, t).is_some() {
                return Err("duplicate tensor name".into());
            }
        }
        Ok(())
    }

    fn matrix(&self, layer: usize, id: usize, proj: usize) -> Result<(Kind, Vec<u8>)> {
        let tag = if id == SHARED { "shexp" } else { "exps" };
        let name = format!("blk.{layer}.ffn_{}_{tag}.weight", PROJECTIONS[proj]);
        let t = self.tensors.get(&name).ok_or("missing projection")?;
        let mut expected = if proj == 2 {
            vec![512, 2048]
        } else {
            vec![2048, 512]
        };
        if id != SHARED {
            expected.push(EXPERTS);
        }
        if id > SHARED
            || t.dims != expected
            || t.shard != 0
            || !matches!(
                t.kind,
                Kind::Q4 | Kind::Q5 | Kind::Q6 | Kind::Q8 | Kind::Iq4Xs
            )
        {
            return Err(format!("unexpected {name}").into());
        }
        let size = t.bytes / if id == SHARED { 1 } else { EXPERTS };
        let mut f = File::open(&self.paths[t.shard])?;
        f.seek(SeekFrom::Start(t.offset + (size * (id % EXPERTS)) as u64))?;
        let mut data = vec![0; size];
        f.read_exact(&mut data)?;
        Ok((t.kind, data))
    }
}

pub(crate) fn co_inference_root(input: &Path) -> Result<&Path> {
    let dir = if input.is_file() {
        input.parent().ok_or("missing GGUF directory")?
    } else {
        input
    };
    let root = if dir.ends_with("UD-Q4_K_M") {
        dir.parent().ok_or("missing model directory")?
    } else {
        dir
    };
    if input.is_file()
        && input != root.join("ud-q4km.pub")
        && !Model::paths(root).iter().any(|p| p == input)
    {
        return Err("expected one of the pinned Qwen4 UD-Q4_K_M shards".into());
    }
    Ok(root)
}

/// Resolve all three source files so a CLI output cannot replace any of them.
pub fn co_inference_inputs(input: &Path) -> Result<[PathBuf; 3]> {
    let root = co_inference_root(input)?;
    let [a, b] = Model::paths(root);
    Ok([root.join("ud-q4km.pub"), a, b])
}

/// Fixed subnetwork for the streaming demo. The UD catalog authenticates
/// complete matrices before any rows are selected. It has no router tensor,
/// so four rows from the shared gate act as the reduced model's router.
pub(crate) fn co_inference_weights(input: &Path) -> Result<([u8; 32], Vec<i16>)> {
    use crate::co_inference::{EXPERTS as N, WIDTH};
    let root = co_inference_root(input)?;
    let key = catalog::Catalog::load(root)?;
    let model = Model::open(root)?;
    let mut h = blake3::Hasher::new_derive_key("spliff/co-inference/ud-q4km/submatrix/v1");
    let mut rows = |id, projection, count| -> Result<Vec<[i16; WIDTH]>> {
        let (kind, data) = key.read(&model, 0, id, projection)?;
        h.update(&key.leaf(0, id)).update(&[projection as u8]);
        let (n, bytes) = kind.layout();
        let width = if projection == 2 { 512 } else { 2048 };
        let stride = width / n * bytes;
        let mut out = Vec::new();
        for row in data.chunks_exact(stride).take(count) {
            let block = blocks::Block::decode(kind, &row[..bytes]);
            out.push(std::array::from_fn(|i| block.integer(i)));
        }
        Ok(out)
    };
    let mut matrix = rows(SHARED, 0, N)?;
    let mut down = [[0; N]; WIDTH];
    for e in 0..N {
        matrix.extend(rows(e, 0, 1)?);
        matrix.extend(rows(e, 1, 1)?);
        for (row, weights) in down.iter_mut().zip(rows(e, 2, WIDTH)?) {
            row[e] = weights[0];
        }
    }
    matrix.extend(down);
    Ok((*h.finalize().as_bytes(), matrix.into_flattened()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn small(count: usize) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((count as u64).to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        for (k, v) in [
            ("split.no", 0u32),
            ("split.count", 2),
            ("split.tensors.count", 912),
        ] {
            bytes.extend((k.len() as u64).to_le_bytes());
            bytes.extend(k.as_bytes());
            bytes.extend(4u32.to_le_bytes());
            bytes.extend(v.to_le_bytes());
        }
        for i in 0..count {
            bytes.extend(1u64.to_le_bytes());
            bytes.push(b'a' + i as u8);
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(256u64.to_le_bytes());
            bytes.extend(12u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32) + 144, 0);
        bytes
    }

    fn parse(data: &[u8]) -> Result<Model> {
        let mut m = Model {
            paths: Default::default(),
            tensors: Default::default(),
            metadata: Default::default(),
        };
        m.header(0, Cursor::new(data), data.len() as u64)?;
        Ok(m)
    }

    #[test]
    fn directory_boundaries() {
        let one = small(1);
        let m = parse(&one).unwrap();
        assert_eq!(m.tensors["a"].offset as usize, one.len() - 144);
        assert!(parse(&small(2)).is_err()); // coincident intervals
        for i in 0..one.len() {
            assert!(parse(&one[..i]).is_err());
        }
        let mut wrong = one;
        wrong[4] = 2;
        assert!(parse(&wrong).is_err());
    }
}
