//! Replay transcripts. A worker returns the first 32 bytes of the same
//! panel XOF it used for the fold. Only the ordered chain crosses workers.
//! Every leaf already includes its index and its live row count.
pub type Fragment = [u8; 32];

pub struct PanelChain {
    key: Fragment,
    root: Option<Fragment>,
}
impl PanelChain {
    pub fn new(key: Fragment) -> Self {
        Self { key, root: None }
    }
    pub fn push(&mut self, leaf: Fragment) {
        self.root = Some(match self.root {
            None => leaf,
            Some(prev) => *blake3::Hasher::new_keyed(&self.key)
                .update(&prev)
                .update(&leaf)
                .finalize()
                .as_bytes(),
        });
    }
    pub fn finish(&self) -> Fragment {
        self.root
            .unwrap_or_else(|| *blake3::keyed_hash(&self.key, &[]).as_bytes())
    }
}
