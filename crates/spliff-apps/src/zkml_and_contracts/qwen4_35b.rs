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
mod dense;
use dense::Dense;
mod products;
mod public;
pub use choices::{greedy, greedy_verifier, routers, routers_verifier};
pub use public::{verify_components, Components, Receipt};
mod trees;
use trees::Trees;

const ROUTED_LEGACY_NAME: &str = "qwen4-35b-a3b/routed-projections";
const MOE_LEGACY_NAME: &str = "qwen4-35b-a3b/moe-projections";
const ROUTED_SALTED_NAME: &str = "qwen4-35b-a3b/routed-projections/v2";
const MOE_SALTED_NAME: &str = "qwen4-35b-a3b/moe-projections/v2";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Version {
    Unsalted,
    Salted,
    Tiled,
}

impl Version {
    fn domain(self, moe: bool) -> &'static str {
        match (moe, self) {
            (true, Self::Tiled) => "qwen4-35b-a3b/moe-projections/v3",
            (false, Self::Tiled) => "qwen4-35b-a3b/routed-projections/v3",
            (true, Self::Salted) => MOE_SALTED_NAME,
            (false, Self::Salted) => ROUTED_SALTED_NAME,
            (true, Self::Unsalted) => MOE_LEGACY_NAME,
            (false, Self::Unsalted) => ROUTED_LEGACY_NAME,
        }
    }
}

fn fresh_salt() -> Result<[u8; 32]> {
    let mut salt = [0u8; 32];
    getrandom::fill(&mut salt).map_err(|_| "endpoint blinding entropy")?;
    Ok(salt)
}

fn has_statement_name(stmt: &[u8], digests: usize, name: &str) -> bool {
    let Some(rest) = stmt
        .get(digests * 32..)
        .and_then(|trailer| trailer.strip_prefix(crate::APP_DOMAIN))
    else {
        return false;
    };
    let len_bytes = (name.len() as u32).to_le_bytes();
    rest.len() >= 4 + name.len()
        && rest[..4] == len_bytes
        && &rest[4..4 + name.len()] == name.as_bytes()
}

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
    /// All 21 integer MoE projections, including the router and shared path.
    Moe,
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
            Scope::Top8 | Scope::Moe => 0..SLOTS,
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

    /// Read selected W4 matrices and any requested dense projections, checking the index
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
                dots.push(Mat::checked(weights, x, y, 2)?);
            }
            records.push(record);
        }
        let dense = Dense::load(self, Some((root, &mut f, &catalog)))?;
        self.build(route, records, dots, dense, Version::Tiled, false)
    }

    /// Reconstruct the key and statement from public parameters alone for
    /// salted endpoint commitments (`blake3(salt || payload)` with a private
    /// 32-byte witness salt per matrix input and output).
    /// Expected BLAKE3 digests are the probability row, then salted input
    /// and i32 LE product commitments per matrix, in rank order with gate/up first.
    /// Down uses signed bytes. All other scopes hash Q4ROWS01 offset bytes.
    /// Moe appends the router, shared gate/up/down and scalar gate pairs.
    pub fn verifier(
        self,
        model: &[u8],
        request: &[u8],
        digests: &[[u8; 32]],
    ) -> Result<(VerifierKey, Vec<u8>)> {
        self.verifier_with_mode(model, request, digests, Version::Tiled)
    }

    /// Reconstruct the key and statement for archived v1 statements whose
    /// matrix endpoint digests hash the raw endpoint bytes without a salt.
    pub fn verifier_unsalted(
        self,
        model: &[u8],
        request: &[u8],
        digests: &[[u8; 32]],
    ) -> Result<(VerifierKey, Vec<u8>)> {
        self.verifier_with_mode(model, request, digests, Version::Unsalted)
    }

    fn digest_count(self) -> Result<usize> {
        let routed = self.ranks()?.len() * self.matrices().len();
        let dense = if matches!(self.scope, Scope::Moe) {
            5
        } else {
            0
        };
        Ok(1 + 2 * (routed + dense))
    }

    /// Read claimed endpoint digests from an existing statement. Accept both
    /// legacy and salted names, and reconstruct the expected metadata.
    /// Callers with independent expected digests should use `verifier`.
    pub fn verifier_for_statement(
        self,
        model: &[u8],
        request: &[u8],
        statement: &[u8],
    ) -> Result<(VerifierKey, Vec<u8>)> {
        let count = self.digest_count()?;
        let moe = matches!(self.scope, Scope::Moe);
        let version = [Version::Tiled, Version::Salted, Version::Unsalted]
            .into_iter()
            .find(|v| has_statement_name(statement, count, v.domain(moe)))
            .ok_or("unexpected projection statement domain")?;
        let digests = statement
            .get(..count * 32)
            .ok_or("short digest list")?
            .as_chunks::<32>()
            .0;
        let result = self.verifier_with_mode(model, request, digests, version)?;
        if result.1 != statement {
            return Err("unexpected projection statement metadata".into());
        }
        Ok(result)
    }

    fn verifier_with_mode(
        self,
        model: &[u8],
        request: &[u8],
        digests: &[[u8; 32]],
        version: Version,
    ) -> Result<(VerifierKey, Vec<u8>)> {
        let ranks = self.ranks()?;
        if model != router::KEY || request != REQUEST || digests.len() != self.digest_count()? {
            return Err("unexpected checkpoint, request or digest count".into());
        }
        // Only dimensions (and salt prefix length) determine tree topology and copy addresses.
        let mut dots = Vec::new();
        for _ in ranks.clone() {
            for which in self.matrices() {
                let (width, channels) = [(2048, 1024), (512, 2048)][which];
                dots.push(Mat::shape(width, channels));
            }
        }
        let mut shape = self.build(
            router::Decision {
                scores: [0; EXPERTS],
                ids: std::array::from_fn(|i| i as u8),
            },
            vec![[[0; 64]; 4]; ranks.len()],
            dots,
            Dense::load(self, None)?,
            version,
            true,
        )?;
        shape.statement[..32 * digests.len()].copy_from_slice(digests.as_flattened());
        Ok((VerifierKey::from_srel(shape.srel), shape.statement))
    }

    fn build(
        self,
        route: router::Decision,
        records: Vec<[[u8; 64]; 4]>,
        dots: Vec<Mat>,
        dense: Option<Dense>,
        version: Version,
        key_only: bool,
    ) -> Result<Witness> {
        const DOT: u16 = 1;
        const RANK: u16 = 2;
        const SELECT: u16 = 3;
        let public_id = 4 + u16::from(dense.is_some());
        let ranks = self.ranks()?;
        let mut public = statement_data(self.position);
        public.extend([
            self.layer as u8,
            ranks.start as u8,
            ranks.end as u8,
            self.matrices().start as u8,
        ]);
        let name = version.domain(dense.is_some());
        let salted = version != Version::Unsalted;
        let mut w = Witness::new(name, &public);
        let mut trees = Trees::new(key_only);
        trees.archived = version != Version::Tiled;
        let scores = route.scores.map(u32::to_le_bytes);
        let probs = trees.hash(scores.as_flattened());
        probs.bind(&mut trees.links, 0, P(RANK, 0, router::SCORES), 1024);
        let mut roots = blake3::hash(scores.as_flattened()).as_bytes().to_vec();
        trees.links.push(Copy(probs.root, P(public_id, 0, 2), 256));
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
            let leaf = trees.derived(&material, b"Q4/expert/v1");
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
                let matrix = mat.weight_tree(&mut trees, 2);
                leaf.bind(&mut trees.links, at.0 + at.1.len() + 1, matrix.root, 32);
                mat.bind(
                    &mut trees, matrix, &mut roots, public_id, &mut ends, DOT, direct, salted,
                );
            }
        }
        let dense_rows = dense.map(|data| data.bind(&mut trees, &mut roots, public_id, salted));
        trees.install(&mut w)?;
        let n = *ends.last().unwrap();
        let spec = if !trees.archived {
            products::tile_spec(DOT, &mut trees.links, 4, direct)
        } else if direct {
            dot_table()
        } else {
            products::spec(DOT, &mut trees.links, 4)
        };
        w.table(spec, n, move |i, r| {
            let j = ends.partition_point(|&end| end <= i) - 1;
            products::write_tile(&dots[j], i - ends[j], r, direct);
        });
        let ids = Arc::new(route.ids.to_vec());
        if trees.archived {
            router::archived_decisions(&mut w, 1);
        } else {
            router::decisions(&mut w, vec![route]);
        }
        router::layer_table(&mut w, self.layer, ids, RouterPrivacy::PrivateMlweOneHot);
        if let Some((mats, edges)) = dense_rows {
            let spec = if trees.archived {
                products::spec(dense::TABLE, &mut trees.links, 8)
            } else {
                products::tile_spec(dense::TABLE, &mut trees.links, 8, false)
            };
            w.table(spec, *edges.last().unwrap(), move |i, r| {
                let j = edges.partition_point(|&end| end <= i) - 1;
                products::write_tile(&mats[j], i - edges[j], r, false);
            });
        }
        trees.finish(&mut w, roots);
        Ok(w)
    }
}

struct Mat {
    weights: Vec<u8>,
    x: Vec<u8>,
    y: Vec<u8>,
    x_salt: [u8; 32],
    y_salt: [u8; 32],
    prefixes: Vec<i32>,
}

impl Drop for Mat {
    fn drop(&mut self) {
        self.weights.zeroize();
        self.x.zeroize();
        self.y.zeroize();
        self.x_salt.zeroize();
        self.y_salt.zeroize();
        self.prefixes.zeroize();
    }
}

impl Mat {
    fn shape(width: usize, channels: usize) -> Self {
        Self {
            weights: Vec::new(),
            x: vec![128; width],
            y: vec![0; channels * 4],
            x_salt: [0; 32],
            y_salt: [0; 32],
            prefixes: vec![],
        }
    }

    fn weight_tree(&self, trees: &mut Trees, pack: usize) -> trees::Span {
        if self.weights.is_empty() {
            trees.hash_shape(self.x.len() / pack * (self.y.len() / 4))
        } else {
            trees.hash(&self.weights)
        }
    }

    // Keep each 128-wide prefix while checking the recorded endpoint.
    // Random access to a witness row then requires no preceding dots.
    fn checked(weights: Vec<u8>, x: Vec<u8>, y: Vec<u8>, pack: usize) -> Result<Self> {
        let width = x.len();
        let mut m = Self {
            weights,
            x,
            y,
            x_salt: fresh_salt()?,
            y_salt: fresh_salt()?,
            prefixes: Vec::new(),
        };
        if !matches!(pack, 1 | 2)
            || !matches!(width, WIDTH | 2048)
            || m.y.len() % 4 != 0
            || m.weights.len() != width / pack * (m.y.len() / 4)
        {
            return Err("invalid projection dimensions".into());
        }
        use rayon::prelude::*;
        let product = if pack == 1 { dense::dot8 } else { dot };
        let parts = width / products::COLS;
        m.prefixes.resize(m.y.len() / 4 * parts, 0);
        m.prefixes
            .par_chunks_exact_mut(parts)
            .zip_eq(m.weights.par_chunks_exact(width / pack))
            .zip_eq(m.y.par_chunks_exact(4))
            .with_min_len(32)
            .try_for_each(|((prefixes, row), out)| -> Result<()> {
                let mut sum = 0i32;
                for ((part, input), dst) in row
                    .chunks_exact(products::COLS / pack)
                    .zip(m.x.chunks_exact(products::COLS))
                    .zip(prefixes)
                {
                    sum += product(part, input);
                    *dst = sum;
                }
                if sum.to_le_bytes() != out {
                    return Err("captured product disagrees with checkpoint".into());
                }
                Ok(())
            })?;
        Ok(m)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind(
        &self,
        trees: &mut Trees,
        matrix: trees::Span,
        roots: &mut Vec<u8>,
        public_id: u16,
        ends: &mut Vec<usize>,
        table: u16,
        direct: bool,
        salted: bool,
    ) {
        let bits = if table == dense::TABLE { 8 } else { 4 };
        let end = products::end(bits);
        let stride = bits as usize * WIDTH / 8;
        let salt_off = if salted { 32 } else { 0 };
        let mut x_pre = Zeroizing::new(Vec::with_capacity(salt_off + self.x.len()));
        let mut y_pre = Zeroizing::new(Vec::with_capacity(salt_off + self.y.len()));
        if salted {
            x_pre.extend_from_slice(&self.x_salt);
            y_pre.extend_from_slice(&self.y_salt);
        }
        let bias = if direct { 128u8 } else { 0 };
        x_pre.extend(self.x.iter().map(|&b| b ^ bias));
        y_pre.extend_from_slice(&self.y);
        let x = trees.hash(&x_pre);
        let y = trees.hash(&y_pre);
        for (span, data) in [(&x, &x_pre), (&y, &y_pre)] {
            trees.links.push(Copy(
                span.root,
                P(public_id, (roots.len() / 32) as u32, 2),
                256,
            ));
            roots.extend(blake3::hash(data).as_bytes());
        }
        if !trees.archived {
            return products::bind_tiles(self, trees, matrix, x, y, salt_off, ends, table);
        }
        let base = *ends.last().unwrap();
        let parts = self.x.len() / WIDTH;
        let n = matrix.bytes / stride;
        let input = |r| P(table, r, 2 + WIDTH as u32 * bits);
        for i in 0..n {
            let row = (base + i) as u32;
            let part = i % parts;
            matrix.bind(&mut trees.links, i * stride, P(table, row, 2), stride);
            if i < parts {
                x.bind(&mut trees.links, salt_off + part * WIDTH, input(row), WIDTH);
                // All 2048-wide projections use the same four blocks as
                // the first routed gate/up input, including the W8 router.
                if parts == 4 && (base != 0 || table == dense::TABLE) {
                    trees.links.push(Copy(
                        P(1, part as u32, 2 + WIDTH as u32 * 4),
                        input(row),
                        4096,
                    ));
                }
            } else {
                trees
                    .links
                    .push(Copy(input((base + part) as u32), input(row), 4096));
            }
            if part == 0 {
                trees.links.push(Pin(P(table, row, end), 32, 0));
            } else {
                trees
                    .links
                    .push(Copy(P(table, row - 1, end + 32), P(table, row, end), 32));
            }
            if part + 1 == parts {
                y.bind(
                    &mut trees.links,
                    salt_off + 4 * (i / parts),
                    P(table, row, end + 32),
                    4,
                );
            }
        }
        ends.push(base + n);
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
        let mut dense_blocks = 0u64;
        for p in &g.trace.projections {
            let macs = u64::from(p.width) * u64::from(p.rows);
            if p.experts == 256 {
                w4 += macs * SLOTS as u64;
            } else {
                assert_eq!(p.experts, 1);
                w8 += macs;
                dense_blocks += u64::from(p.width.div_ceil(WIDTH as u32)) * u64::from(p.rows);
            }
        }
        assert_eq!((w4, w8), (1_006_632_960, 2_315_075_584));
        let dots = w4 / WIDTH as u64;
        assert_eq!(dots, 1_966_080);
        assert_eq!(dense_blocks, 4_853_408);
        assert_eq!(dense_blocks * 66 + 80 * w8, 185_526_371_648);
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
        let (vk_legacy, expected_legacy) =
            spec.verifier_unsalted(router::KEY, REQUEST, &[[23; 32]; 5])?;
        let links = &vk_legacy.srel.hotwire.as_ref().unwrap().bindings;
        assert!(vk.srel.hotwire.as_ref().unwrap().bindings.len() < links.len());
        assert_eq!(vk.srel.tables[1].num_wires, 12546);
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
        assert!(has_statement_name(&expected_legacy, 5, ROUTED_LEGACY_NAME));
        assert!(!has_statement_name(&expected, 5, ROUTED_LEGACY_NAME));
        assert_ne!(vk.srel.vk_digest(), vk_legacy.srel.vk_digest());
        Ok(())
    }

    #[test]
    fn salted_scalar_gate_digest_hides_i32_endpoint() {
        let gate_y = 2048i32.to_le_bytes();
        let make = |x_salt: [u8; 32], y_salt: [u8; 32]| {
            let mat = Mat {
                weights: vec![1; 2048],
                x: vec![129; 2048],
                y: gate_y.to_vec(),
                x_salt,
                y_salt,
                prefixes: vec![],
            };
            let mut trees = Trees::default();
            let matrix = trees.hash(&mat.weights);
            let mut roots = Vec::new();
            let mut ends = vec![0];
            mat.bind(
                &mut trees,
                matrix,
                &mut roots,
                5,
                &mut ends,
                dense::TABLE,
                false,
                true,
            );
            (roots, trees.links)
        };
        let (roots_a, links_a) = make([0x11; 32], [0x22; 32]);
        let (roots_b, links_b) = make([0x44; 32], [0x55; 32]);
        assert_eq!(roots_a.len(), 64);
        assert_ne!(&roots_a[32..64], blake3::hash(&gate_y).as_bytes());
        assert_ne!(&roots_a[32..64], &roots_b[32..64]);
        assert_eq!(
            &roots_a[32..64],
            blake3::hash(&[[0x22; 32].as_slice(), &gate_y].concat()).as_bytes()
        );
        // The salt stays private witness data and never enters the relation links.
        assert_eq!(links_a, links_b);
    }
}
