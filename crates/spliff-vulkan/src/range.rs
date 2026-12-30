//! The root-to-leaf traversal consumes a layer before any deeper one.
//! Binding N nodes overwrites the N/2 slots of the previous layer, which
//! are now dead. Four equal banks keep every allocation at most 2 GiB.
use crate::{
    device::{self, Lease, Storage},
    resident::{decode, encode, failure, Proof},
    VulkanRdnaEngine,
};
use spliff_core::E4;
use spliff_prover::{
    stage1::RangeTree,
    ProveError::{Layout, Unsupported},
};

struct Tree<'a> {
    gpu: Lease<'a>,
    banks: Vec<Storage<'a>>,
    digits: Option<Storage<'a>>,
    pole: E4,
    params: [u32; 10],
    nodes: u32,
    next: usize,
}

impl Drop for Tree<'_> {
    fn drop(&mut self) {
        let mut storages = std::mem::take(&mut self.banks);
        if let Some(d) = self.digits.take() {
            storages.push(d);
        }
        for slot in 1..=5 {
            self.gpu.bind(slot, None);
        }
        if let Err(msg) = self.gpu.release_all(storages) {
            eprintln!("Vulkan range proof could not clear device memory: {msg}");
        }
    }
}

fn element(v: &[u32]) -> E4 {
    E4(std::array::from_fn(|i| decode(&v[2 * i..])))
}

pub fn build<'a>(
    engine: &'a VulkanRdnaEngine,
    digits: &[i16],
    start: usize,
    counts: &[i64],
    pole: E4,
) -> Proof<Box<dyn RangeTree + 'a>> {
    let n = digits.len();
    let hist = counts.len();
    if !n.is_power_of_two()
        || !(1 << 14..=1 << 27).contains(&n)
        || !(2..=65536).contains(&hist)
        || !hist.is_power_of_two()
    {
        return Err(Unsupported);
    }
    if start % hist != 0
        || start.checked_add(hist).is_none_or(|end| end > n)
        || counts.iter().any(|&x| !(0..=n as i64).contains(&x))
    {
        return Err(Layout);
    }
    let gpu = Lease::new(&engine.gpu).map_err(failure)?;
    if !gpu.int64 {
        return Err(Unsupported);
    }
    let bank = n / 4;
    let mut banks = Vec::with_capacity(4);
    for _ in 0..4 {
        match gpu.alloc(bank * 16) {
            Ok(b) => banks.push(b),
            Err(_) => {
                let _ = gpu.release_all(banks);
                return Err(Unsupported);
            }
        }
    }
    let leaves = match gpu.alloc(n / 2 + hist) {
        Ok(l) => l,
        Err(_) => {
            let _ = gpu.release_all(banks);
            return Err(Unsupported);
        }
    };
    let mut tree = Tree {
        gpu,
        banks,
        digits: Some(leaves),
        pole,
        params: [bank as u32, 0, 0, 0, start as u32, hist as u32, 0, 0, 0, 0],
        nodes: 0,
        next: 0,
    };
    let leaves = tree.digits.as_ref().unwrap();
    for (i, b) in tree.banks.iter().chain([leaves]).enumerate() {
        tree.gpu.bind(i as u32 + 1, Some(b));
    }
    for (i, chunk) in digits.chunks(1 << 24).enumerate() {
        let mut data: Vec<_> = chunk
            .chunks_exact(2)
            .map(|v| v[0] as u16 as u32 | ((v[1] as u16 as u32) << 16))
            .collect();
        let len = data.len() as u32;
        tree.gpu.upload(0, &data);
        device::wipe_host(&mut data);
        tree.gpu.begin(0..len, 0..0).map_err(failure)?;
        tree.gpu.stamp(1);
        tree.gpu.store(leaves, (i as u32) << 23, 0..len);
        tree.gpu.finish(0..0).map_err(failure)?;
    }
    let mut args = encode([pole, pole.mul(pole)].into_iter().flat_map(|e| e.0));
    args.extend(counts.iter().map(|&x| x as u32));
    tree.gpu.upload(0, &args);
    tree.gpu
        .begin(0..args.len() as u32, 0..0)
        .map_err(failure)?;
    tree.gpu.stamp(1);
    tree.gpu.store(leaves, (n / 2) as u32, 16..args.len() as u32);
    tree.gpu.barrier();
    let mut m = n as u32 / 2;
    while m >= 2 {
        tree.params[2] = m;
        tree.params[3] = m;
        dispatch(&tree.gpu, device::PARENTS, &tree.params);
        tree.gpu.barrier();
        tree.params[1] = m;
        m /= 2;
    }
    tree.gpu.finish(0..0).map_err(failure)?;
    Ok(Box::new(tree))
}

fn dispatch(gpu: &device::Gpu, kernel: usize, p: &[u32; 10]) {
    let groups = p[3].div_ceil(128);
    gpu.dispatch(kernel, p, groups.min(32768), groups.div_ceil(32768));
}

impl RangeTree for Tree<'_> {
    fn layer(&mut self, depth: usize) -> Proof<()> {
        let n = self.params[0] * 4;
        if depth < self.next || depth >= n.ilog2() as usize {
            return Err(Layout);
        }
        self.next = depth + 1;
        self.nodes = 2 << depth;
        self.params[1] = if self.nodes == n { 0 } else { self.nodes };
        self.params[6] = u32::from(self.nodes == n);
        Ok(())
    }
    fn quadratic(&mut self, low: &[E4], high: &[E4], mix: E4, swap: bool) -> Proof<[E4; 2]> {
        if !low.len().is_power_of_two()
            || !high.len().is_power_of_two()
            || low.len().checked_mul(high.len()) != Some(self.nodes as usize / 4)
            || low.len() + high.len() > 16384 - 5
        {
            return Err(Layout);
        }
        let mr = mix.mul(self.pole);
        let constant = self.pole.add(self.pole).add(mr.mul(self.pole));
        let weights = encode(
            [mix, constant, E4::ONE.add(mr)]
                .iter()
                .chain(low)
                .chain(high)
                .flat_map(|v| v.0),
        );
        let gpu = &self.gpu;
        gpu.upload(16, &weights);
        gpu.begin(16..16 + weights.len() as u32, 0..0)
            .map_err(failure)?;
        gpu.stamp(1);
        let mut p = self.params;
        p[7] = low.len() as u32;
        p[8] = u32::from(swap);
        p[9] = p[7].div_ceil(128).min(8192 / high.len() as u32);
        let blocks = p[9] * high.len() as u32;
        gpu.dispatch(device::QUADRATIC, &p, blocks, 1);
        gpu.barrier();
        p[3] = blocks;
        p[7] = 0;
        gpu.dispatch(device::QUADRATIC, &p, 1, 1);
        gpu.finish(40..56).map_err(failure)?;
        let out = gpu.read(40..56);
        Ok([element(&out), element(&out[8..])])
    }
    fn bind(&mut self, x: E4) -> Proof<()> {
        if self.nodes < 4 {
            return Err(Layout);
        }
        let gpu = &self.gpu;
        gpu.upload(16, &encode(x.0.into_iter()));
        gpu.begin(16..24, 0..0).map_err(failure)?;
        gpu.stamp(1);
        self.nodes /= 2;
        self.params[2] = self.nodes;
        self.params[3] = self.nodes;
        dispatch(gpu, device::BIND_RANGE, &self.params);
        gpu.finish(0..0).map_err(failure)?;
        self.params[1] = self.nodes;
        self.params[6] *= 2;
        Ok(())
    }
    fn pairs(&mut self) -> Proof<Vec<[[E4; 2]; 2]>> {
        if !(2..=1024).contains(&self.nodes) {
            return Err(Layout);
        }
        let gpu = &self.gpu;
        let n = self.nodes * 16;
        gpu.begin(0..0, 0..0).map_err(failure)?;
        gpu.stamp(1);
        gpu.load(&self.banks[0], n..2 * n, 16);
        gpu.finish(16..16 + n).map_err(failure)?;
        Ok(gpu
            .read(16..16 + n)
            .chunks_exact(32)
            .map(|v| {
                std::array::from_fn(|i| std::array::from_fn(|j| element(&v[i * 16 + j * 8..])))
            })
            .collect())
    }
}
