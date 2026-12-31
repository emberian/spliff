//! Opt-in per-dispatch and transfer timestamps. The usual four query slots
//! and fence stay in place. Extra pairs are consumed only after that fence.
use super::{err, vk, Gpu, Result, KERNEL_NAMES};
use std::{cell::RefCell, collections::BTreeMap};

const PAIRS: usize = 2048;
const FIRST: u32 = 4;

#[derive(Default)]
struct Total {
    count: usize,
    ms: f64,
    bytes: usize,
}

#[derive(Default)]
pub(super) struct Profile {
    pub(super) pending: Vec<(&'static str, usize)>,
    ticks: Vec<u64>,
    totals: BTreeMap<&'static str, Total>,
    submissions: usize,
    dropped: usize,
}

impl Profile {
    pub(super) fn enabled() -> Option<RefCell<Self>> {
        std::env::var_os("SPLIFF_VULKAN_TIMINGS").map(|_| RefCell::default())
    }

    pub(super) fn report(&mut self) {
        if self.submissions != 0 {
            eprintln!(
                "vulkan submissions={} untimed={}",
                self.submissions, self.dropped
            );
            for (name, t) in &self.totals {
                eprintln!(
                    "vulkan {name} count={} ms={:.3} bytes={}",
                    t.count, t.ms, t.bytes
                );
            }
        }
        self.submissions = 0;
        self.dropped = 0;
        self.totals.clear();
    }
}

impl Gpu {
    pub(super) fn query_count(&self) -> u32 {
        FIRST
            + if self.profile.is_some() {
                2 * PAIRS as u32
            } else {
                0
            }
    }

    pub(super) fn profile_start(&self, label: &'static str, words: usize) -> Option<u32> {
        let mut p = self.profile.as_ref()?.borrow_mut();
        if p.pending.len() == PAIRS {
            p.dropped += 1;
            return None;
        }
        let index = FIRST + 2 * p.pending.len() as u32;
        p.pending.push((label, words * 4));
        self.stamp(index);
        Some(index + 1)
    }

    pub(super) fn profile_dispatch(&self, kernel: usize) -> Option<u32> {
        self.profile_start(KERNEL_NAMES[kernel], 0)
    }

    pub(super) fn profile_end(&self, end: Option<u32>) {
        if let Some(i) = end {
            // In particular, CP DMA copies can keep running past an
            // unguarded bottom-of-pipe timestamp on RADV.
            self.barrier();
            self.stamp(i);
        }
    }

    pub(super) fn collect_profile(&self, mask: u64) -> Result<()> {
        let Some(profile) = &self.profile else {
            return Ok(());
        };
        let p = &mut *profile.borrow_mut();
        if p.pending.is_empty() {
            return Ok(());
        }
        p.ticks.resize(p.pending.len() * 2, 0);
        // SAFETY: only written query pairs in the just-fenced buffer.
        unsafe {
            self.device
                .get_query_pool_results(
                    self.queries,
                    FIRST,
                    &mut p.ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
                .map_err(err)?;
        }
        for ((label, bytes), pair) in p.pending.drain(..).zip(p.ticks.chunks_exact(2)) {
            let total = p.totals.entry(label).or_default();
            total.count += 1;
            total.bytes += bytes;
            total.ms += (pair[1].wrapping_sub(pair[0]) & mask) as f64 * self.period * 1e-6;
        }
        Ok(())
    }

    pub(super) fn record_submission(&self) {
        if let Some(p) = &self.profile {
            p.borrow_mut().submissions += 1;
        }
    }
}
