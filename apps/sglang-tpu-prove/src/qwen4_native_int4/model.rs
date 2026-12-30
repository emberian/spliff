//! Offline catalog. The public key contains only the dense digest and one
//! digest per (layer, expert). The private index also holds per-piece hashes.
use crate::{
    descriptor::{self, Part},
    hash, Digest, Result,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scope {
    Full,
    Layer31,
}
impl Scope {
    pub fn layers(self) -> usize {
        if self == Self::Full {
            40
        } else {
            1
        }
    }
    pub fn parse(b: u8) -> Result<Self> {
        match b {
            40 => Ok(Self::Full),
            1 => Ok(Self::Layer31),
            _ => Err("bad scope".into()),
        }
    }
    pub fn parts(self) -> Vec<Part> {
        if self == Self::Full {
            return descriptor::layout();
        }
        let mut p = vec![
            Part {
                name: "rows".into(),
                bytes: 64 * 2048,
            },
            Part {
                name: "rows.scale".into(),
                bytes: 64 * 4,
            },
        ];
        p.extend(descriptor::layout().into_iter().filter(|p| {
            p.name.starts_with("layers.31.mlp.experts.")
                || p.name.starts_with("layers.31.mlp.gate.weight")
        }));
        p
    }
    pub fn layer(self, i: usize) -> usize {
        if self == Self::Full {
            i
        } else {
            31
        }
    }
}
pub fn experts(p: &Part) -> usize {
    if p.name.contains(".mlp.experts.") {
        256
    } else {
        1
    }
}
pub fn bits(p: &Part) -> usize {
    if !p.name.ends_with(".scale")
        && (experts(p) == 256 || p.name.contains("ngram_embedding.shard_"))
    {
        4
    } else {
        8
    }
}
pub type Record = [Digest; 2];
pub struct Catalog {
    pub scope: Scope,
    pub records: Vec<Vec<Record>>,
}
pub struct Model {
    pub scope: Scope,
    pub dense: Digest,
    pub leaves: Vec<Digest>,
    pub root: Digest,
}

impl Catalog {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"Q4INDEX1".to_vec();
        out.push(self.scope.layers() as u8);
        for d in self.records.iter().flatten().flatten() {
            out.extend(d)
        }
        out
    }
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let mut data = raw.strip_prefix(b"Q4INDEX1").ok_or("catalog version")?;
        let scope = Scope::parse(*data.first().ok_or("empty catalog")?)?;
        data = &data[1..];
        let mut records = vec![];
        for p in scope.parts() {
            let n = experts(&p) * 64;
            if data.len() < n {
                return Err("truncated catalog".into());
            }
            records.push(
                data[..n]
                    .chunks_exact(64)
                    .map(|r| [r[..32].try_into().unwrap(), r[32..].try_into().unwrap()])
                    .collect(),
            );
            data = &data[n..];
        }
        if !data.is_empty() {
            return Err("trailing catalog data".into());
        }
        Ok(Self { scope, records })
    }
    pub fn model(&self) -> Model {
        let mut dense = blake3::Hasher::new_derive_key("Q4/dense/v1");
        let parts = self.scope.parts();
        dense.update(&descriptor::header(&parts));
        let mut rows =
            vec![blake3::Hasher::new_derive_key("Q4/expert/v1"); 256 * self.scope.layers()];
        assert_eq!(self.records.len(), parts.len());
        for (p, rs) in parts.iter().zip(&self.records) {
            assert_eq!(rs.len(), experts(p));
            for (i, r) in rs.iter().enumerate() {
                let dst = if rs.len() == 1 {
                    &mut dense
                } else {
                    let layer = p.name.split('.').nth(1).unwrap().parse::<usize>().unwrap()
                        - self.scope.layer(0);
                    &mut rows[256 * layer + i]
                };
                dst.update(p.name.as_bytes())
                    .update(&[0])
                    .update(&[i as u8])
                    .update(&r[0])
                    .update(&r[1]);
            }
        }
        Model::new(
            self.scope,
            *dense.finalize().as_bytes(),
            rows.iter().map(|h| *h.finalize().as_bytes()).collect(),
        )
    }
}
fn parent(l: &Digest, r: &Digest) -> Digest {
    hash("node", &[l, r])
}
fn tree(leaves: &[Digest]) -> Vec<Digest> {
    let n = leaves.len().next_power_of_two();
    let mut t = vec![[0; 32]; 2 * n];
    t[n..n + leaves.len()].copy_from_slice(leaves);
    for j in (1..n).rev() {
        t[j] = parent(&t[2 * j], &t[2 * j + 1])
    }
    t
}
impl Model {
    pub fn new(scope: Scope, dense: Digest, leaves: Vec<Digest>) -> Self {
        assert_eq!(leaves.len(), 256 * scope.layers());
        let root = hash(
            "model",
            &[&[scope.layers() as u8], &dense, &tree(&leaves)[1]],
        );
        Self {
            scope,
            dense,
            leaves,
            root,
        }
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"Q4PM60K1".to_vec();
        out.push(self.scope.layers() as u8);
        out.extend(self.dense);
        out.extend(self.leaves.as_flattened());
        out
    }
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let data = raw
            .strip_prefix(b"Q4PM60K1")
            .ok_or("expected native PM60 verification key")?;
        let scope = Scope::parse(*data.first().ok_or("empty model")?)?;
        if data.len() != 33 + scope.layers() * 256 * 32 {
            return Err("wrong verification key length".into());
        }
        Ok(Self::new(
            scope,
            data[1..33].try_into().unwrap(),
            data[33..]
                .chunks_exact(32)
                .map(|x| x.try_into().unwrap())
                .collect(),
        ))
    }
    // The verifier caches the authenticated leaf table. Deduplicate per
    // layer, never across layers or at a fixed rank.
    pub fn scheduled(&self, schedule: &[u8]) -> Result<(Digest, usize)> {
        if schedule.len() != self.scope.layers() * 512 {
            return Err("schedule length".into());
        }
        let mut h = blake3::Hasher::new_derive_key("Q4/active/v1");
        h.update(&self.root).update(schedule);
        let mut n = 0;
        for (l, ids) in schedule.chunks_exact(512).enumerate() {
            let mut seen = [false; 256];
            for row in ids.chunks_exact(8) {
                for (j, &e) in row.iter().enumerate() {
                    if row[..j].contains(&e) {
                        return Err("duplicate expert".into());
                    }
                    if !std::mem::replace(&mut seen[e as usize], true) {
                        n += 1;
                        h.update(&self.leaves[l * 256 + e as usize]);
                    }
                }
            }
        }
        Ok((*h.finalize().as_bytes(), n))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn union_and_scope() {
        let m = Model::new(Scope::Full, [1; 32], vec![[2; 32]; 10240]);
        let mut s: Vec<u8> = (0..20480).map(|i| (i % 8) as u8).collect();
        assert_eq!(m.scheduled(&s).unwrap().1, 320);
        s[0] = 8;
        assert_eq!(m.scheduled(&s).unwrap().1, 321);
        s[0] = 1;
        assert!(m.scheduled(&s).is_err());
        let mut x = m.encode();
        assert_eq!(Model::parse(&x).unwrap().root, m.root);
        *x.last_mut().unwrap() ^= 1;
        assert_ne!(Model::parse(&x).unwrap().root, m.root);
    }
}
