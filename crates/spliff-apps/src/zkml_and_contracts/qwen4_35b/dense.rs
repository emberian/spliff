//! Dense catalog and all five W8 matrices of one MoE block.
use super::*;

pub(super) const TABLE: u16 = 4;

pub(super) struct Dense {
    material: Vec<u8>,
    pins: Vec<(usize, Vec<u8>)>,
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
        let header = layout::header(&parts);
        let mut material = header.clone();
        let mut pins = vec![(0, header)];
        let mut fields = std::collections::HashMap::new();
        for part in parts.iter().filter(|p| !p.name.contains(".mlp.experts.")) {
            let mut prefix = part.name.as_bytes().to_vec();
            prefix.extend([0, 0]); // name terminator and dense record number
            pins.push((material.len(), prefix.clone()));
            material.extend(prefix);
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

        let mut matrices = Vec::new();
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
            let (weights, x, y, x_salt, y_salt) = match &mut src {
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
                    for (row, out) in weights.chunks_exact(width).zip(y.chunks_exact(4)) {
                        if dot8(row, &x).to_le_bytes() != out {
                            return Err("dense product disagrees with checkpoint".into());
                        }
                    }
                    (weights, x, y, fresh_salt()?, fresh_salt()?)
                }
                None => (
                    vec![0; width * channels],
                    vec![128; width],
                    vec![0; channels * 4],
                    [0; 32],
                    [0; 32],
                ),
            };
            matrices.push((
                offset,
                Mat {
                    weights,
                    x,
                    y,
                    x_salt,
                    y_salt,
                },
            ));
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
        for (i, bytes) in self.pins {
            span.pin(&mut trees.links, i, &bytes);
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
        let mut mats = Vec::new();
        for (offset, mat) in self.matrices {
            let matrix = trees.hash(&mat.weights);
            span.bind(&mut trees.links, offset, matrix.root, 32);
            // All inputs of width 2048 share the first routed gate/up row.
            mat.bind(trees, matrix, roots, public, &mut ends, TABLE, false, salted);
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
