use super::*;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use spliff_core::{transform_ring60, Ring60};

const MAGIC: &[u8; 8] = b"UDPM60V1";
const RECORD: usize = 65;
const HEADER: usize = 8 + 40 + 2 * 64;
const SIZE: usize = HEADER + LAYERS * (EXPERTS + 1) * 3 * RECORD;
const ROOT: &str = "27519b97340198798ee90b05e67e065f96475b0c95066cca81ec1851af85b7cc";

pub(super) struct Catalog(Vec<u8>);

pub(crate) fn is_pinned_catalog(data: &[u8]) -> bool {
    data.len() == SIZE
        && data.starts_with(&header())
        && blake3::hash(data).to_hex().as_str() == ROOT
}

fn header() -> Vec<u8> {
    [
        MAGIC.as_slice(),
        REVISION.as_bytes(),
        SHA256[0].as_bytes(),
        SHA256[1].as_bytes(),
    ]
    .concat()
}

// One injective PM60 image per original block, included in the pinned
// `UDPM60V1` catalog commitment (`ROOT`) during one-time `setup()`.
// `Catalog::read` authenticates active weight slices against `record[0]`
// (GGML kind) and `record[1..33]` (raw BLAKE3 digest) without recomputing
// the PM60 transform.
fn image(kind: Kind, data: &[u8]) -> blake3::Hash {
    let mut h = blake3::Hasher::new_derive_key("spliff/gguf/pm60/v1");
    for block in data.chunks_exact(kind.layout().1) {
        let mut ring: Ring60 = [0; 64];
        for (dst, chunk) in ring.iter_mut().zip(block.chunks(7)) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            *dst = u64::from_le_bytes(word);
        }
        transform_ring60(&mut ring, false);
        h.update(ring.map(u64::to_le_bytes).as_flattened());
    }
    h.finalize()
}

/// Check both complete shards, then emit the deterministic public catalog
/// and a tab-separated directory for independent inspection.
pub fn setup(root: &Path) -> Result<()> {
    let m = Model::open(root)?;
    let mut directory = String::new();
    for (i, meta) in m.metadata.iter().enumerate() {
        for (name, value) in meta {
            directory.push_str(&format!("{i}\t{name}\t{value:?}\n"));
        }
    }
    for (name, t) in &m.tensors {
        directory.push_str(&format!(
            "{}\t{name}\t{:?}\t{}\t{:?}\t{}\t{}\n",
            t.shard, t.dims, t.kind as u32, t.kind, t.offset, t.bytes
        ));
    }
    m.paths
        .par_iter()
        .zip(SHA256)
        .try_for_each(|(path, expected)| -> Result<()> {
            let mut h = Sha256::new();
            let mut f = File::open(path)?;
            let mut buf = vec![0; 1 << 20];
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                h.update(&buf[..n]);
            }
            if format!("{:x}", h.finalize()) != expected {
                return Err("GGUF SHA-256 mismatch".into());
            }
            Ok(())
        })?;
    let mut bytes = header();
    bytes.reserve_exact(SIZE - HEADER);
    for layer in 0..LAYERS {
        let records: Vec<_> = (0..(EXPERTS + 1) * 3)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let (kind, raw) = m.matrix(layer, i / 3, i % 3)?;
                let mut record = [0; RECORD];
                record[0] = kind as u8;
                record[1..33].copy_from_slice(blake3::hash(&raw).as_bytes());
                record[33..].copy_from_slice(image(kind, &raw).as_bytes());
                Ok(record)
            })
            .collect::<Result<_>>()?;
        bytes.extend_from_slice(records.as_flattened());
    }
    let digest = blake3::hash(&bytes).to_hex();
    println!("catalog {digest} ({} bytes)", bytes.len());
    if digest.as_str() != ROOT {
        return Err("unexpected catalog digest".into());
    }
    fs::write(root.join("directory.tsv"), directory)?;
    fs::write(root.join("ud-q4km.pub"), bytes)?;
    Ok(())
}

impl Catalog {
    pub(super) fn load(root: &Path) -> Result<Self> {
        let mut data = Vec::with_capacity(SIZE + 1);
        File::open(root.join("ud-q4km.pub"))?
            .take(SIZE as u64 + 1)
            .read_to_end(&mut data)?;
        if !is_pinned_catalog(&data) {
            return Err("incorrect UD-Q4_K_M model key".into());
        }
        Ok(Self(data))
    }

    fn records(&self, layer: usize, id: usize) -> &[u8] {
        let off = HEADER + (layer * (EXPERTS + 1) + id) * 3 * RECORD;
        &self.0[off..off + 3 * RECORD]
    }

    pub(super) fn leaf(&self, layer: usize, id: usize) -> [u8; 32] {
        let mut h = blake3::Hasher::new_derive_key("spliff/gguf/expert/v1");
        h.update(&[layer as u8])
            .update(&(id as u16).to_le_bytes())
            .update(self.records(layer, id));
        *h.finalize().as_bytes()
    }

    pub(super) fn read(
        &self,
        m: &Model,
        layer: usize,
        id: usize,
        proj: usize,
    ) -> Result<(Kind, Vec<u8>)> {
        let record = &self.records(layer, id)[proj * RECORD..][..RECORD];
        let (kind, raw) = m.matrix(layer, id, proj)?;
        if record[0] != kind as u8 || record[1..33] != blake3::hash(&raw).as_bytes()[..] {
            return Err("GGUF projection differs from pinned catalog".into());
        }
        Ok((kind, raw))
    }
}
