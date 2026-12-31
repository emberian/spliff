//! Dense catalog and all five W8 matrices of one MoE block.
use super::*;

pub(super) const TABLE: u16 = 4;

pub(super) struct Dense {
    material: Vec<u8>,
    pins: Vec<std::ops::Range<usize>>,
    matrices: Vec<(usize, Mat)>,
}

impl Dense {
    pub fn load(
        spec: Projections,
        mut src: Option<(&Path, &mut File, &std::collections::HashMap<String, &[u8]>)>,
    ) -> Result<Option<Self>> {
        if !matches!(spec.scope, Scope::Moe) {
            return Ok(None);
        }
        let parts = layout::layout();
        let g = layout::geometry(&parts);
        let mut material = layout::header(&parts);
        let dense = parts.iter().filter(|p| !p.name.contains(".mlp.experts."));
        material.reserve(dense.clone().map(|p| p.name.len() + 66).sum());
        let mut pins = Vec::with_capacity(parts.len() + 1);
        pins.push(0..material.len());
        let mut fields = std::collections::HashMap::with_capacity(parts.len());
        for part in dense {
            let start = material.len();
            material.extend_from_slice(part.name.as_bytes());
            material.extend([0, 0]); // name terminator and dense record number
            pins.push(start..material.len());
            fields.insert(part.name.as_str(), material.len());
            let record = match &src {
                Some((_, _, catalog)) => *catalog.get(&part.name).ok_or("dense record")?,
                None => &[0; 64],
            };
            material.extend(record);
        }
        if src.is_some() && blake3::derive_key("Q4/dense/v1", &material) != router::KEY[9..41] {
            return Err("dense catalog disagrees with pinned key".into());
        }

        let mut matrices = Vec::with_capacity(5);
        for suffix in [
            "gate",
            "shared_expert.gate_proj",
            "shared_expert.up_proj",
            "shared_expert.down_proj",
            "shared_expert_gate",
        ] {
            let label = format!("layers.{}.mlp.{suffix}", spec.layer);
            let name = format!("{label}.weight");
            let offset = *fields.get(name.as_str()).ok_or("dense weight")?;
            let m = g
                .trace
                .projections
                .iter()
                .find(|m| m.name == label)
                .ok_or("dense projection")?;
            let width = m.width as usize;
            let channels = m.rows as usize;
            let matrix = match &mut src {
                Some((root, trace, _)) => {
                    let path = root.join("weights").join(&name);
                    if path.metadata()?.len() != (channels * width) as u64 {
                        return Err("wrong dense tensor length".into());
                    }
                    let weights = std::fs::read(path)?;
                    if blake3::hash(&weights).as_bytes() != &material[offset..offset + 32] {
                        return Err("wrong dense tensor digest".into());
                    }
                    let x = read(
                        &mut **trace,
                        m.inputs + (spec.position * width) as u64,
                        width,
                    )?;
                    let y = read(
                        &mut **trace,
                        m.products + (4 * spec.position * channels) as u64,
                        4 * channels,
                    )?;
                    Mat::checked(weights, x, y, 1)?
                }
                None => Mat::shape(width, channels),
            };
            matrices.push((offset, matrix));
        }
        Ok(Some(Self {
            material,
            pins,
            matrices,
        }))
    }

    pub fn bind(
        self,
        trees: &mut Trees,
        roots: &mut Vec<u8>,
        public: u16,
        salted: bool,
    ) -> (Vec<Mat>, Vec<usize>) {
        let span = trees.derived(&self.material, b"Q4/dense/v1");
        for range in self.pins {
            span.pin(&mut trees.links, range.start, &self.material[range]);
        }
        let P(t, r, w) = span.root;
        for (i, b) in router::KEY[9..41].chunks_exact(8).enumerate() {
            trees.links.push(Pin(
                P(t, r, w + 64 * i as u32),
                64,
                u64::from_le_bytes(b.try_into().unwrap()),
            ));
        }
        let mut ends = vec![0];
        let mut mats = Vec::with_capacity(self.matrices.len());
        for (offset, mat) in self.matrices {
            let matrix = mat.weight_tree(trees, 1);
            span.bind(&mut trees.links, offset, matrix.root, 32);
            // All inputs of width 2048 share the first routed gate/up row.
            mat.bind(
                trees, matrix, roots, public, &mut ends, TABLE, false, salted,
            );
            mats.push(mat);
        }
        (mats, ends)
    }
}

pub(super) fn dot8(w: &[u8], x: &[u8]) -> i32 {
    w.iter()
        .zip(x)
        .map(|(&a, &b)| i32::from(a as i8) * (i32::from(b) - 128))
        .sum()
}
