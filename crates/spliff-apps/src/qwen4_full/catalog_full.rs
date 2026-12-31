//! Streaming setup authenticates the very same bytes that become page leaves.
//! Tensor descriptors and page paths are independently verifiable. No shard,
//! directory, or catalog is needed at verification time.
use super::*;
use crate::unsloth_gguf::{self as gguf, Kind, Model, REVISION, SHA256};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Cursor, Read},
    ops::Range,
    path::Path,
};

type Hash = [u8; 32];
const COUNT: usize = 912;
const MAGIC: &[u8; 8] = b"Q4FULL01";
const PUBLIC: &[u8] = include_bytes!("../../fixtures/qwen4/ud-full912.pub");
pub const MODEL_ROOT: Hash = [
    94, 144, 216, 175, 95, 190, 51, 44, 0, 25, 250, 36, 233, 80, 227, 24, 114, 56, 243, 215, 65,
    56, 140, 190, 204, 171, 149, 217, 245, 21, 150, 16,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleConfig {
    pub multipliers: [u64; 3],
    pub sizes: [u64; 16],
    pub offsets: [u64; 16],
    pub eos: u32,
    pub layer: usize,
}

impl PleConfig {
    fn from_model(m: &Model) -> Result<Self> {
        let get = |k: &str| -> Result<&str> {
            m.metadata[0]
                .get(&format!("qwen4exp.{k}"))
                .map(String::as_str)
                .ok_or_else(|| format!("missing {k}").into())
        };
        for (key, expected) in [
            ("ple.ngram_size", "3"),
            ("ple.heads_per_ngram", "8"),
            ("ple.conv_kernel", "4"),
            ("ple.layers", "[1]"),
            ("attention.indexer.top_k", "2048"),
            ("rope.dimension_count", "64"),
            ("rope.freq_base", "10000000"),
            ("hyper_connection.count", "4"),
            ("hyper_connection.low_rank", "256"),
            ("attention.layer_norm_rms_epsilon", "0.000001"),
            ("context_length", "1048576"),
        ] {
            if get(key)? != expected {
                return Err(format!("wrong {key}").into());
            }
        }
        Ok(Self {
            multipliers: serde_json::from_str(get("ple.layer_multipliers")?)?,
            sizes: serde_json::from_str(get("ple.head_vocab_sizes")?)?,
            offsets: serde_json::from_str(get("ple.head_offsets")?)?,
            eos: get("ple.eos_token_id")?.parse()?,
            layer: serde_json::from_str::<[usize; 1]>(get("ple.layers")?)?[0],
        })
    }

    fn encode(&self) -> Vec<u8> {
        self.multipliers
            .iter()
            .chain(&self.sizes)
            .chain(&self.offsets)
            .copied()
            .chain([self.eos as u64, self.layer as u64])
            .flat_map(u64::to_le_bytes)
            .collect()
    }

    pub fn rows(&self, tokens: &[u32]) -> [usize; 16] {
        let mut ctx = [self.eos; 3];
        for (i, &t) in tokens.iter().rev().take(3).enumerate() {
            if i > 0 && t == self.eos {
                break;
            }
            ctx[i] = t;
        }
        let [a, b, c] =
            std::array::from_fn(|i| u64::from(ctx[i]).wrapping_mul(self.multipliers[i]));
        std::array::from_fn(|h| {
            let hash = if h < 8 { a ^ b } else { a ^ b ^ c };
            (hash % self.sizes[h] + self.offsets[h]) as usize
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: u32,
    pub shard: usize,
    pub offset: u64,
}

impl TensorInfo {
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product()
    }
    pub fn row_bytes(&self) -> usize {
        let (n, b) = self.kind().layout();
        self.dims[0] / n * b
    }
    pub(super) fn kind(&self) -> Kind {
        Kind::parse(self.ggml_type).expect("validated kind")
    }

    // Whole experts, or at most 2^20 coefficients for other matrices.
    pub fn page_rows(&self) -> usize {
        ((1 << 20) / self.dims[0]).min(self.rows())
    }
    pub fn page_count(&self) -> usize {
        self.rows().div_ceil(self.page_rows())
    }
    pub fn page_range(&self, page: usize) -> Result<(u64, usize)> {
        if page >= self.page_count() {
            return Err("invalid tensor page".into());
        }
        let first = page * self.page_rows();
        let n = self.page_rows().min(self.rows() - first);
        Ok((
            self.offset + first as u64 * self.row_bytes() as u64,
            n * self.row_bytes(),
        ))
    }
    fn encode(&self) -> Vec<u8> {
        let mut b = vec![self.name.len() as u8];
        b.extend(self.name.as_bytes());
        b.extend([
            self.shard as u8,
            self.ggml_type as u8,
            self.dims.len() as u8,
        ]);
        b.extend(self.offset.to_le_bytes());
        for &n in &self.dims {
            b.extend((n as u32).to_le_bytes());
        }
        b
    }
    fn validate(&self) -> Result<()> {
        let (n, _) = Kind::parse(self.ggml_type)?.layout();
        if self.shard > 1
            || self.name.len() > 255
            || self.name.is_empty()
            || !(1..=3).contains(&self.dims.len())
            || self.dims.contains(&0)
            || self.dims[0] > 8192
            || !self.dims[0].is_multiple_of(n)
            || self.dims[1..]
                .iter()
                .try_fold(1usize, |x, &y| x.checked_mul(y))
                .is_none_or(|v| v > 160003584)
            || self.offset > 1 << 36
        {
            return Err("invalid full catalog descriptor".into());
        }
        Ok(())
    }
}

fn hash(domain: u8, parts: &[&[u8]]) -> Hash {
    let mut h = blake3::Hasher::new_derive_key("spliff/qwen4/full/v1");
    h.update(&[domain]);
    for x in parts {
        h.update(x);
    }
    h.finalize().into()
}

fn root_of(ple: &PleConfig, tree: Hash) -> Hash {
    hash(
        4,
        &[
            MAGIC,
            REVISION.as_bytes(),
            SHA256[0].as_bytes(),
            SHA256[1].as_bytes(),
            b"q24-row-i16-rna/q20-sat/inv48/eps1099512/factors10/rope48",
            &SCALE.to_le_bytes(),
            &fixed::EPS.to_le_bytes(),
            fixed::TABLES,
            &ple.encode(),
            &tree,
        ],
    )
}

fn branch(leaves: &[Hash], mut index: usize) -> (Hash, Vec<Hash>) {
    let mut level = leaves.to_vec();
    level.resize(level.len().next_power_of_two(), [0; 32]);
    let mut proof = vec![];
    while level.len() > 1 {
        proof.push(level[index ^ 1]);
        index >>= 1;
        level = level
            .chunks_exact(2)
            .map(|p| hash(1, &[&p[0], &p[1]]))
            .collect();
    }
    (level[0], proof)
}

fn ascend(mut value: Hash, mut index: usize, len: usize, path: &[Hash]) -> Result<Hash> {
    if index >= len || path.len() != len.next_power_of_two().ilog2() as usize {
        return Err("wrong Merkle path".into());
    }
    for sibling in path {
        value = if index & 1 == 0 {
            hash(1, &[&value, sibling])
        } else {
            hash(1, &[sibling, &value])
        };
        index >>= 1;
    }
    Ok(value)
}

#[derive(Clone, Debug)]
pub struct TensorOpening {
    pub info: TensorInfo,
    pub ple: PleConfig,
    pub index: usize,
    pub page: usize,
    pub page_path: Vec<Hash>,
    pub tensor_path: Vec<Hash>,
}

impl TensorOpening {
    /// The caller specifies the expected coordinate, so an otherwise valid
    /// opening from a different tensor or page cannot be substituted.
    pub fn verify(&self, root: Hash, name: &str, page: usize, bytes: &[u8]) -> Result<()> {
        self.info.validate()?;
        if self.info.name != name
            || self.page != page
            || self.info.page_range(page)?.1 != bytes.len()
        {
            return Err("wrong tensor opening".into());
        }
        let pages = ascend(
            hash(0, &[bytes]),
            page,
            self.info.page_count(),
            &self.page_path,
        )?;
        let leaf = hash(2, &[&self.info.encode(), &pages]);
        let tree = ascend(leaf, self.index, COUNT, &self.tensor_path)?;
        if root_of(&self.ple, tree) != root {
            return Err("model root mismatch".into());
        }
        Ok(())
    }
}

struct Entry {
    info: TensorInfo,
    pages: Vec<Hash>,
}

pub struct FullQwen4Catalog {
    ple: PleConfig,
    entries: BTreeMap<String, Entry>,
    leaves: Vec<Hash>,
    root: Hash,
}

impl FullQwen4Catalog {
    fn new(ple: PleConfig, entries: BTreeMap<String, Entry>) -> Result<Self> {
        if entries.len() != COUNT {
            return Err("expected 912 tensor entries".into());
        }
        let leaves: Vec<_> = entries
            .values()
            .map(|e| hash(2, &[&e.info.encode(), &branch(&e.pages, 0).0]))
            .collect();
        let root = root_of(&ple, branch(&leaves, 0).0);
        Ok(Self {
            ple,
            entries,
            leaves,
            root,
        })
    }
    pub fn root(&self) -> Hash {
        self.root
    }
    pub fn ple(&self) -> &PleConfig {
        &self.ple
    }
    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &TensorInfo> {
        self.entries.values().map(|x| &x.info)
    }
    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.entries
            .get(name)
            .map(|x| &x.info)
            .ok_or_else(|| format!("unknown tensor {name}").into())
    }
    pub fn opening(&self, name: &str, page: usize) -> Result<TensorOpening> {
        let info = self.tensor(name)?;
        info.page_range(page)?;
        let index = self.entries.keys().position(|s| s == name).unwrap();
        Ok(TensorOpening {
            info: info.clone(),
            ple: self.ple.clone(),
            index,
            page,
            page_path: branch(&self.entries[name].pages, page).1,
            tensor_path: branch(&self.leaves, index).1,
        })
    }
    pub fn pages(&self, name: &str, first: usize, rows: usize) -> Result<Range<usize>> {
        let t = self.tensor(name)?;
        if rows == 0 || first.checked_add(rows).is_none_or(|end| end > t.rows()) {
            return Err("bad tensor row range".into());
        }
        Ok(first / t.page_rows()..(first + rows).div_ceil(t.page_rows()))
    }
    pub fn verify_page(&self, name: &str, page: usize, bytes: &[u8]) -> Result<()> {
        let t = self.tensor(name)?;
        if bytes.len() != t.page_range(page)?.1
            || hash(0, &[bytes]) != self.entries[name].pages[page]
        {
            return Err(format!("unauthenticated {name} page {page}").into());
        }
        Ok(())
    }

    /// One sequential pass per shard, including every byte of padding and metadata.
    pub fn build(input: &Path) -> Result<Self> {
        let m = Model::open(gguf::co_inference_root(input)?)?;
        let ple = PleConfig::from_model(&m)?;
        let shards = m
            .paths
            .par_iter()
            .enumerate()
            .map(|(i, path)| -> Result<Vec<Entry>> {
                let mut f = File::open(path)?;
                let mut digest = Sha256::new();
                let mut tensors: Vec<_> = m.tensors.iter().filter(|(_, t)| t.shard == i).collect();
                tensors.sort_by_key(|(_, t)| t.offset);
                let mut result = vec![];
                let mut pos = 0;
                let mut buf = vec![0u8; 4 << 20];
                for (name, t) in tensors {
                    let info = TensorInfo {
                        name: name.clone(),
                        dims: t.dims.clone(),
                        shard: i,
                        ggml_type: t.kind as u32,
                        offset: t.offset,
                    };
                    info.validate()?;
                    while pos < t.offset {
                        let n = (t.offset - pos).min(buf.len() as u64) as usize;
                        f.read_exact(&mut buf[..n])?;
                        digest.update(&buf[..n]);
                        pos += n as u64;
                    }
                    let mut pages = vec![];
                    for page in 0..info.page_count() {
                        let (offset, n) = info.page_range(page)?;
                        if pos != offset {
                            return Err("GGUF page misaligned".into());
                        }
                        f.read_exact(&mut buf[..n])?;
                        digest.update(&buf[..n]);
                        pages.push(hash(0, &[&buf[..n]]));
                        pos += n as u64;
                    }
                    result.push(Entry { info, pages });
                }
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    digest.update(&buf[..n]);
                }
                if format!("{:x}", digest.finalize()) != SHA256[i] {
                    return Err("GGUF SHA-256 mismatch".into());
                }
                Ok(result)
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(
            ple,
            shards
                .into_iter()
                .flatten()
                .map(|e| (e.info.name.clone(), e))
                .collect(),
        )
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(self.ple.encode());
        for e in self.entries.values() {
            out.extend(e.info.encode());
            out.extend(e.pages.as_flattened());
        }
        out
    }

    pub fn pinned() -> Result<Self> {
        Self::from_bytes(PUBLIC, MODEL_ROOT)
    }

    pub fn from_bytes(bytes: &[u8], expected: Hash) -> Result<Self> {
        fn get<const N: usize>(r: &mut Cursor<&[u8]>) -> Result<[u8; N]> {
            let mut b = [0; N];
            r.read_exact(&mut b)?;
            Ok(b)
        }
        if bytes.len() > 4 << 20 || !bytes.starts_with(MAGIC) {
            return Err("bad full catalog".into());
        }
        let mut r = Cursor::new(&bytes[8..]);
        let mut cfg = [0u64; 37];
        for n in &mut cfg {
            *n = u64::from_le_bytes(get(&mut r)?);
        }
        let ple = PleConfig {
            multipliers: cfg[..3].try_into()?,
            sizes: cfg[3..19].try_into()?,
            offsets: cfg[19..35].try_into()?,
            eos: cfg[35].try_into()?,
            layer: cfg[36].try_into()?,
        };
        let mut entries = BTreeMap::new();
        for _ in 0..COUNT {
            let mut s = vec![0; get::<1>(&mut r)?[0] as usize];
            r.read_exact(&mut s)?;
            let name = String::from_utf8(s)?;
            if entries.last_key_value().is_some_and(|(k, _)| k >= &name) {
                return Err("disordered full catalog".into());
            }
            let [shard, kind, rank] = get(&mut r)?;
            let offset = u64::from_le_bytes(get(&mut r)?);
            let mut dims = vec![];
            for _ in 0..rank {
                dims.push(u32::from_le_bytes(get(&mut r)?) as usize);
            }
            let info = TensorInfo {
                name: name.clone(),
                shard: shard.into(),
                ggml_type: kind.into(),
                offset,
                dims,
            };
            info.validate()?;
            let mut pages = Vec::new();
            for _ in 0..info.page_count() {
                pages.push(get(&mut r)?);
            }
            entries.insert(name, Entry { info, pages });
        }
        if r.position() + 8 != bytes.len() as u64 {
            return Err("trailing full catalog bytes".into());
        }
        let catalog = Self::new(ple, entries)?;
        if catalog.root != expected {
            return Err("wrong full catalog root".into());
        }
        Ok(catalog)
    }
}
