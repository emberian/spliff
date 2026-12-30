//! Standalone subrelations for the pinned, quantized Qwen4-35B-A3B trace.
//! The private router probabilities and integer endpoints are bound to
//! public digests. These statements leave their FP32 producers external.
use super::*;
use spliff_core::srel::{
    Port as P,
    WireLink::{Copy, Pin},
};
use spliff_verify::VerifierKey;
mod choices;
mod products;
pub use choices::{greedy, greedy_verifier, routers, routers_verifier};
mod trees;
use trees::Trees;

fn capture(root: &Path, g: &layout::Geometry) -> Result<File> {
    let mut f = File::open(root.join("trace/projections"))?;
    if f.metadata()?.len() != g.projection_bytes {
        return Err("wrong projection file length".into());
    }
    for (offset, header) in &g.trace.headers {
        if &read(&mut f, *offset, header.len())? != header {
            return Err("Q4ROWS01 header".into());
        }
    }
    Ok(f)
}

fn statement_data(position: usize) -> Vec<u8> {
    [
        blake3::hash(router::KEY).as_bytes().as_slice(),
        REQUEST,
        &[position as u8],
    ]
    .concat()
}

#[derive(Clone, Copy)]
pub enum Scope {
    /// Only the first ranked expert's 2048 by 512 down projection.
    Down,
    /// Both W4 matrices of one rank in 0..8.
    Expert(usize),
    /// All eight active gate/up and down matrix products.
    Top8,
}

/// One real token position. Position 47 feeds the first generated token.
#[derive(Clone, Copy)]
pub struct Projections {
    pub layer: usize,
    pub position: usize,
    pub scope: Scope,
}

impl Projections {
    fn ranks(self) -> Result<std::ops::Range<usize>> {
        if self.position >= 64 || self.layer >= LAYERS {
            return Err("invalid layer or position".into());
        }
        Ok(match self.scope {
            Scope::Down => 0..1,
            Scope::Expert(i) if i < SLOTS => i..i + 1,
            Scope::Expert(_) => return Err("invalid expert rank".into()),
            Scope::Top8 => 0..SLOTS,
        })
    }

    fn names(self) -> [String; 4] {
        let p = format!("layers.{}.mlp.experts.", self.layer);
        [
            "gate_up_proj",
            "gate_up_proj.scale",
            "down_proj",
            "down_proj.scale",
        ]
        .map(|s| format!("{p}{s}"))
    }

    fn matrices(self) -> std::ops::Range<usize> {
        if matches!(self.scope, Scope::Down) {
            1..2
        } else {
            0..2
        }
    }

    /// Read only selected W4 matrices, checking the native setup index
    /// before building the independent in-circuit authentication path.
    pub fn witness(self, root: &Path) -> Result<Witness> {
        let ranks = self.ranks()?;
        let g = layout::geometry(&layout::layout());
        let mut f = capture(root, &g)?;
        let d = &g.trace.routers[self.layer];
        let route = router::Decision::parse(
            &read(&mut f, d.probabilities + self.position as u64 * 1024, 1024)?,
            &read(&mut f, d.ranks + self.position as u64 * 8, 8)?,
        )?;
        let index = std::fs::read(root.join("index"))?;
        let catalog = router::catalog(&index)?;
        let names = self.names();
        let mut records = Vec::new();
        let mut dots = Vec::new();
        for slot in ranks {
            let id = route.ids[slot] as usize;
            let mut record = [[0; 64]; 4];
            for (dest, name) in record.iter_mut().zip(&names) {
                dest.copy_from_slice(&catalog[name][id * 64..][..64]);
            }
            for which in self.matrices() {
                let name = &names[2 * which];
                let m = g
                    .trace
                    .projections
                    .iter()
                    .find(|m| &m.name == name)
                    .ok_or("projection")?;
                let width = m.width as usize;
                let channels = m.rows as usize;
                let bytes = width * channels / 2;
                let file = File::open(root.join("weights").join(name))?;
                if file.metadata()?.len() != (EXPERTS * bytes) as u64 {
                    return Err("wrong expert tensor length".into());
                }
                let weights = read(file, (id * bytes) as u64, bytes)?;
                if blake3::hash(&weights).as_bytes() != &record[2 * which][..32] {
                    return Err("wrong expert content hash".into());
                }
                let row = (self.position * SLOTS + slot) as u64;
                let x = read(&mut f, m.inputs + row * width as u64, width)?;
                let y = read(
                    &mut f,
                    m.products + row * (4 * channels) as u64,
                    4 * channels,
                )?;
                for (packed, out) in weights.chunks_exact(width / 2).zip(y.chunks_exact(4)) {
                    if dot(packed, &x).to_le_bytes() != out {
                        return Err("captured product disagrees with checkpoint".into());
                    }
                }
                dots.push(Mat { weights, x, y });
            }
            records.push(record);
        }
        self.build(route, records, dots)
    }

    /// Reconstruct the key and statement from public parameters alone.
    /// Expected BLAKE3 digests are the probability row, then input
    /// and i32 LE product per matrix, in rank order with gate/up first.
    /// Down uses signed bytes. Expert and Top8 hash Q4ROWS01 offset bytes.
    pub fn verifier(
        self,
        model: &[u8],
        request: &[u8],
        digests: &[[u8; 32]],
    ) -> Result<(VerifierKey, Vec<u8>)> {
        let ranks = self.ranks()?;
        if model != router::KEY
            || request != REQUEST
            || digests.len() != 1 + 2 * ranks.len() * self.matrices().len()
        {
            return Err("unexpected checkpoint, request or digest count".into());
        }
        // Only dimensions determine the tree topology and copy addresses.
        let mut dots = Vec::new();
        for _ in ranks.clone() {
            for which in self.matrices() {
                let (width, channels) = [(2048, 1024), (512, 2048)][which];
                dots.push(Mat {
                    weights: vec![0; width * channels / 2],
                    x: vec![128; width],
                    y: vec![0; channels * 4],
                });
            }
        }
        let mut shape = self.build(
            router::Decision {
                scores: [0; EXPERTS],
                ids: std::array::from_fn(|i| i as u8),
            },
            vec![[[0; 64]; 4]; ranks.len()],
            dots,
        )?;
        shape.statement[..32 * digests.len()].copy_from_slice(digests.as_flattened());
        Ok((VerifierKey::from_srel(shape.srel), shape.statement))
    }

    fn build(
        self,
        route: router::Decision,
        records: Vec<[[u8; 64]; 4]>,
        dots: Vec<Mat>,
    ) -> Result<Witness> {
        const DOT: u16 = 1;
        const RANK: u16 = 2;
        const SELECT: u16 = 3;
        const PUBLIC: u16 = 4;
        let ranks = self.ranks()?;
        let mut public = statement_data(self.position);
        public.extend([
            self.layer as u8,
            ranks.start as u8,
            ranks.end as u8,
            self.matrices().start as u8,
        ]);
        let mut w = Witness::new("qwen4-35b-a3b/routed-projections", &public);
        let mut trees = Trees::default();
        let scores = route.scores.map(u32::to_le_bytes);
        let probs = trees.hash(scores.as_flattened());
        probs.bind(&mut trees.links, 0, P(RANK, 0, router::SCORES), 1024);
        let mut roots = blake3::hash(scores.as_flattened()).as_bytes().to_vec();
        trees.links.push(Copy(probs.root, P(PUBLIC, 0, 2), 256));
        for j in 0..8 {
            trees.links.push(Copy(
                P(RANK, 0, router::HOT + j * 256),
                P(SELECT, 0, 2 + j * router::SLOT_BITS as u32),
                256,
            ));
        }
        let mut ends = vec![0];
        let direct = matches!(self.scope, Scope::Down);
        let mut matrices = dots.iter();
        for (slot, record) in ranks.zip(records) {
            // Rebuild Q4/expert/v1. Pin the ordered names, copy the same
            // selected ID into every record and bind each consumed hash.
            let names = self.names();
            let mut material = Vec::new();
            let mut fields = Vec::new();
            for (name, data) in names.into_iter().zip(record) {
                let mut prefix = name.into_bytes();
                prefix.push(0);
                fields.push((material.len(), prefix.clone()));
                material.extend(prefix);
                material.push(route.ids[slot]);
                material.extend(data);
            }
            let leaf = trees.expert(&material);
            let selected = 2 + (slot * router::SLOT_BITS + EXPERTS) as u32;
            trees
                .links
                .push(Copy(leaf.root, P(SELECT, 0, selected), 256));
            for (start, prefix) in &fields {
                leaf.pin(&mut trees.links, *start, prefix);
                leaf.bind(
                    &mut trees.links,
                    start + prefix.len(),
                    P(RANK, 0, router::IDS + 8 * slot as u32),
                    1,
                );
            }
            for which in self.matrices() {
                let mat = matrices.next().ok_or("missing matrix")?;
                let at = &fields[2 * which];
                let matrix = trees.hash(&mat.weights);
                leaf.bind(&mut trees.links, at.0 + at.1.len() + 1, matrix.root, 32);
                let input: Vec<_> = mat
                    .x
                    .iter()
                    .map(|b| if direct { b ^ 128 } else { *b })
                    .collect();
                let x = trees.hash(&input);
                let y = trees.hash(&mat.y);
                for (span, data) in [(&x, &input), (&y, &mat.y)] {
                    trees.links.push(Copy(
                        span.root,
                        P(PUBLIC, (roots.len() / 32) as u32, 2),
                        256,
                    ));
                    roots.extend(blake3::hash(data).as_bytes());
                }
                let base = *ends.last().unwrap();
                let parts = mat.x.len() / WIDTH;
                let n = mat.weights.len() * 2 / WIDTH;
                for i in 0..n {
                    let row = (base + i) as u32;
                    let part = i % parts;
                    matrix.bind(&mut trees.links, i * WIDTH / 2, P(DOT, row, 2), WIDTH / 2);
                    let input = |r| P(DOT, r, 2 + WIDTH as u32 * 4);
                    if i < parts {
                        x.bind(&mut trees.links, part * WIDTH, input(row), WIDTH);
                        // Gate/up is a broadcast across the eight ranks.
                        // Its first four blocks belong to the first matrix.
                        if which == 0 && base != 0 {
                            trees.links.push(Copy(input(part as u32), input(row), 4096));
                        }
                    } else {
                        trees
                            .links
                            .push(Copy(input((base + part) as u32), input(row), 4096));
                    }
                    if part == 0 {
                        trees.links.push(Pin(P(DOT, row, END), 32, 0));
                    } else {
                        trees
                            .links
                            .push(Copy(P(DOT, row - 1, END + 32), P(DOT, row, END), 32));
                    }
                    if part + 1 == parts {
                        y.bind(&mut trees.links, 4 * (i / parts), P(DOT, row, END + 32), 4);
                    }
                }
                ends.push(base + n);
            }
        }
        trees.install(&mut w)?;
        let n = *ends.last().unwrap();
        let spec = if direct {
            dot_table()
        } else {
            products::spec(DOT, &mut trees.links)
        };
        w.table(spec, n, move |i, r| {
            let j = ends.partition_point(|&end| end <= i) - 1;
            dots[j].write(i - ends[j], r, direct);
        });
        let ids = Arc::new(route.ids.to_vec());
        router::decisions(&mut w, vec![route]);
        router::layer_table(&mut w, self.layer, ids, RouterPrivacy::PrivateMlweOneHot);
        trees.finish(&mut w, roots);
        Ok(w)
    }
}

struct Mat {
    weights: Vec<u8>,
    x: Vec<u8>,
    y: Vec<u8>,
}

impl Mat {
    fn write(&self, i: usize, r: &mut Row, direct: bool) {
        let start = i * WIDTH;
        let offset = start % self.x.len();
        let row = start / self.x.len();
        let packed = &self.weights[start / 2..][..WIDTH / 2];
        let x = &self.x[offset..][..WIDTH];
        let before = dot(
            &self.weights[(start - offset) / 2..start / 2],
            &self.x[..offset],
        );
        let after = if offset + WIDTH == self.x.len() {
            i32::from_le_bytes(self.y[4 * row..][..4].try_into().unwrap())
        } else {
            before + dot(packed, x)
        };
        if direct {
            put_dot(r, packed, x, before, after);
        } else {
            products::write(r, packed, x, before, after);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_projection_counts() {
        let g = layout::geometry(&layout::layout());
        let mut w4 = 0u64;
        let mut w8 = 0u64;
        for p in &g.trace.projections {
            let macs = u64::from(p.width) * u64::from(p.rows);
            if p.experts == 256 {
                w4 += macs * SLOTS as u64;
            } else {
                assert_eq!(p.experts, 1);
                w8 += macs;
            }
        }
        assert_eq!((w4, w8), (1_006_632_960, 2_315_075_584));
        let dots = w4 / WIDTH as u64;
        assert_eq!(dots, 1_966_080);
        assert_eq!(dots * u64::from(dot_table().num_wires), 44_421_611_520);
        assert_eq!(32 * w4 + 64 * w8, 180_377_092_096);
        assert_eq!(g.weight_bytes, 29_950_207_672);
    }

    #[test]
    fn public_inputs_and_dot_chains() -> Result<()> {
        let spec = Projections {
            layer: 0,
            position: 47,
            scope: Scope::Expert(0),
        };
        assert!(spec.verifier(&[], REQUEST, &[[0; 32]; 5]).is_err());
        assert!(spec.verifier(router::KEY, &[], &[[0; 32]; 5]).is_err());
        assert!(spec.verifier(router::KEY, REQUEST, &[[0; 32]; 3]).is_err());
        let invalid = Projections {
            scope: Scope::Expert(8),
            ..spec
        };
        assert!(invalid
            .verifier(router::KEY, REQUEST, &[[0; 32]; 5])
            .is_err());
        let (vk, expected) = spec.verifier(router::KEY, REQUEST, &[[23; 32]; 5])?;
        assert_eq!(&expected[..160], &[23; 160]);
        let links = &vk.srel.hotwire.as_ref().unwrap().bindings;
        assert_eq!(
            links
                .iter()
                .filter(|l| matches!(l, Pin(P(1, _, END), 32, 0)))
                .count(),
            3072
        );
        let copies: Vec<_> = links
            .iter()
            .filter_map(|l| match l {
                Copy(P(1, a, x), P(1, b, END), 32) if *x == END + 32 => Some((*a, *b)),
                _ => None,
            })
            .collect();
        assert_eq!(copies.len(), 3 * 1024);
        assert!(copies
            .into_iter()
            .all(|(a, b)| b == a + 1 && b < 4096 && b % 4 != 0));
        Ok(())
    }
}
