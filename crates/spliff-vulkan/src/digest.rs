//! GPU leaves and aligned 64-chunk subtrees. Read all roots of a batch
//! together. A chunk counter is local to one panel, never table-sized.
use crate::device::Gpu;
use blake3::hazmat::{merge_subtrees_non_root, merge_subtrees_root_xof, Mode};
type Cv = [u8; 32];

pub struct Digest {
    key: Cv,
    index: u32,
    chain: spliff_cpu::composite::PanelChain,
    fragments: Option<Vec<Cv>>,
}
impl Digest {
    pub fn new(key: Cv) -> Self {
        Self {
            key,
            index: 0,
            chain: spliff_cpu::composite::PanelChain::new(key),
            fragments: None,
        }
    }
    pub fn range(key: Cv, index: usize) -> Result<Self, String> {
        Ok(Self {
            index: index
                .try_into()
                .map_err(|_| "table exceeds panel counter")?,
            fragments: Some(vec![]),
            ..Self::new(key)
        })
    }
    pub fn into_fragments(self) -> Vec<Cv> {
        self.fragments.unwrap()
    }
    pub fn finish(self) -> Cv {
        self.chain.finish()
    }

    pub fn record(
        &mut self,
        gpu: &Gpu,
        gram: &[u32],
        images: u32,
        dst: u32,
        rows: u32,
        cols: u32,
    ) -> u32 {
        let words = 4 + cols * (spliff_core::b4::IMAGE as u32 + cols + gram[7]);
        let count = words.div_ceil(256);
        let mut params = vec![
            images, gram[4], gram[5], gram[6], cols, rows, self.index, words, dst,
        ];
        params.extend(
            self.key
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap())),
        );
        gpu.dispatch(crate::device::PANEL_DIGEST, &params, count.div_ceil(64), 1);
        self.index += 1;
        count
    }

    pub fn consume(&mut self, data: &[u32], count: u32, cols: usize) -> Vec<i8> {
        let mut stack: Vec<(u32, Cv)> = Vec::new();
        let mut i = 0;
        let mode = Mode::KeyedHash(&self.key);
        while i < count {
            let group = i / 64;
            let (slot, size) = if group == 0 {
                (i, 1)
            } else if group + 1 == count.div_ceil(64) {
                (64 + i % 64, 1)
            } else {
                (128 + group, 64)
            };
            let cv = std::array::from_fn(|j| data[slot as usize * 8 + j / 4].to_le_bytes()[j % 4]);
            // Leave the final root pair unmerged for ROOT/XOF.
            while stack.len() >= 2 && stack[stack.len() - 2].0 == stack[stack.len() - 1].0 {
                let (n, r) = stack.pop().unwrap();
                let l = stack.pop().unwrap().1;
                stack.push((n * 2, merge_subtrees_non_root(&l, &r, mode)));
            }
            stack.push((size, cv));
            i += size;
        }
        let mut right = stack.pop().unwrap().1;
        while stack.len() > 1 {
            right = merge_subtrees_non_root(&stack.pop().unwrap().1, &right, mode);
        }
        let mut xof = merge_subtrees_root_xof(&stack[0].1, &right, mode);
        let mut root = [0; 32];
        xof.fill(&mut root);
        if let Some(parts) = &mut self.fragments {
            parts.push(root)
        } else {
            self.chain.push(root)
        }
        xof.set_position(0);
        let mut alpha = Vec::with_capacity(cols);
        while alpha.len() < cols {
            let mut block = [0; 128];
            xof.fill(&mut block);
            alpha.extend(
                block
                    .into_iter()
                    .filter(|&b| b != 255)
                    .take(cols - alpha.len())
                    .map(|b| b.wrapping_sub(127) as i8),
            );
        }
        alpha
    }
}
