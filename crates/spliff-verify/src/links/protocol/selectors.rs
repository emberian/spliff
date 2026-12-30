//! On wasm32 the zero-import allocator rounds each buffer up to a power
//! of two. Doubling millions of (row, coefficient) pairs in a single Vec
//! per column can exhaust linear memory. Fill fixed-size buffers in order.
use super::F;
use alloc::vec::Vec;

type Entry = (usize, F);
const ENTRIES: usize = (16 << 10) / core::mem::size_of::<Entry>();

#[derive(Clone, Default)]
pub struct Selectors {
    chunks: Vec<Vec<Entry>>,
    len: usize,
}

impl Selectors {
    pub(super) fn push(&mut self, value: Entry) {
        if self.chunks.last().is_none_or(|v| v.len() == ENTRIES) {
            self.chunks.push(Vec::with_capacity(ENTRIES));
        }
        self.chunks.last_mut().unwrap().push(value);
        self.len += 1;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = &Entry> {
        self.into_iter()
    }
}

impl<'a> IntoIterator for &'a Selectors {
    type Item = &'a Entry;
    type IntoIter = core::iter::Flatten<core::slice::Iter<'a, Vec<Entry>>>;

    fn into_iter(self) -> Self::IntoIter {
        self.chunks.iter().flatten()
    }
}
