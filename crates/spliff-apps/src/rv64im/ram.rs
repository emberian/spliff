//! Byte addresses, accessed only at aligned 64-bit word bases. Keep the
//! presence of a zero word observable for the rollup's output check.
use std::collections::BTreeMap;

const PAGE_BITS: usize = 16;
const WORDS: usize = 1 << (PAGE_BITS - 3);
const LOW: usize = 256;

struct Page {
    words: [u64; WORDS],
    live: [u64; WORDS / 64],
}

impl Page {
    fn new() -> Box<Self> {
        Box::new(Self {
            words: [0; WORDS],
            live: [0; WORDS / 64],
        })
    }

    #[inline]
    fn cell(&mut self, i: usize) -> &mut u64 {
        let mask = 1 << (i % 64);
        let flags = &mut self.live[i / 64];
        if *flags & mask == 0 {
            *flags |= mask;
            self.words[i] = 0;
        }
        &mut self.words[i]
    }
}

pub(super) struct Ram {
    pages: [Option<Box<Page>>; LOW + 2],
    other: BTreeMap<u64, u64>,
}

impl Default for Ram {
    fn default() -> Self {
        Self {
            pages: [const { None }; LOW + 2],
            other: BTreeMap::new(),
        }
    }
}

impl Ram {
    // The pointer chase spaces pairs of words 2^51 bytes apart. Give
    // those 8192 pairs two pages instead of allocating 512 MiB of holes.
    // Node zero stays in low RAM. Test the full address before narrowing.
    #[inline]
    fn slot(addr: u64) -> Option<(usize, usize)> {
        debug_assert_eq!(addr & 7, 0);
        if addr < (LOW << PAGE_BITS) as u64 {
            Some((addr as usize >> PAGE_BITS, (addr as usize / 8) % WORDS))
        } else if addr & ((1 << 51) - 16) == 0x8000 {
            let i = (addr >> 51) as usize * 2 + ((addr >> 3) & 1) as usize;
            Some((LOW + i / WORDS, i % WORDS))
        } else {
            None
        }
    }

    pub(super) fn clear(&mut self) {
        for page in self.pages.iter_mut().flatten() {
            page.live.fill(0);
        }
        self.other.clear();
    }

    #[inline]
    pub(super) fn cell(&mut self, addr: u64) -> &mut u64 {
        if let Some((page, i)) = Self::slot(addr) {
            self.pages[page].get_or_insert_with(Page::new).cell(i)
        } else {
            self.other.entry(addr).or_default()
        }
    }

    pub(super) fn get(&self, addr: &u64) -> Option<&u64> {
        if let Some((page, i)) = Self::slot(*addr) {
            let p = self.pages[page].as_ref()?;
            (p.live[i / 64] >> (i % 64) & 1 != 0).then(|| &p.words[i])
        } else {
            self.other.get(addr)
        }
    }

    // Ordinary loads can read constants in the image. Instruction fetch
    // itself uses only the decoded ROM.
    pub(super) fn load_image(&mut self, code: &[u8]) {
        for (i, bytes) in code.chunks(1 << PAGE_BITS).enumerate() {
            let page =
                self.pages[(super::START as usize >> PAGE_BITS) + i].get_or_insert_with(Page::new);
            let (words, tail) = bytes.as_chunks::<8>();
            for (dst, &src) in page.words.iter_mut().zip(words) {
                *dst = u64::from_le_bytes(src);
            }
            if !tail.is_empty() {
                page.words[words.len()] = u32::from_le_bytes(tail.try_into().unwrap()).into();
            }
            let n = bytes.len().div_ceil(8);
            page.live[..n / 64].fill(!0);
            if n % 64 != 0 {
                page.live[n / 64] = (1 << (n % 64)) - 1;
            }
        }
    }
}

#[cfg(test)]
impl std::ops::Index<&u64> for Ram {
    type Output = u64;
    fn index(&self, addr: &u64) -> &u64 {
        self.get(addr).expect("absent guest word")
    }
}

#[test]
fn sparse_words_do_not_alias_and_reset_between_blocks() {
    let mut ram = Ram::default();
    let addresses = [
        0,
        0x8000,
        0x8008,
        0xfff8,
        0x10000,
        0xff_fff8,
        0x100_0000,
        (1 << 51) + 0x8000,
        (1 << 51) + 0x8008,
        (1 << 51) + 0x8010,
        (1 << 63) + 0x8000,
        (8191 << 51) + 0x8008,
        u64::MAX - 7,
    ];
    for (i, a) in addresses.into_iter().enumerate() {
        assert_eq!(ram.get(&a), None);
        *ram.cell(a) = i as u64;
    }
    for (i, a) in addresses.into_iter().enumerate() {
        assert_eq!(ram[&a], i as u64);
    }
    ram.clear();
    for a in addresses {
        assert_eq!(ram.get(&a), None);
        assert_eq!(*ram.cell(a), 0);
    }
    ram.load_image(&vec![0xab; (1 << PAGE_BITS) + 4]);
    assert_eq!(ram[&0x1fff8], 0xabab_abab_abab_abab);
    assert_eq!(ram[&0x20000], 0xabab_abab);
    assert_eq!(ram.get(&0x20008), None);
}
